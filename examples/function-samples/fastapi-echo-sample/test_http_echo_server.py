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

import importlib.util
import os
from pathlib import Path
import unittest
from unittest import mock

from fastapi.testclient import TestClient

SERVER = Path(__file__).with_name("http_echo_server.py")


def load_server(**limits):
    """Import a fresh copy of the server with the given limit environment variables."""
    env = {name: str(value) for name, value in limits.items()}
    with mock.patch.dict(os.environ, env):
        # Limits exported in the developer's shell must not change the defaults under test.
        for name in [name for name in os.environ if name.startswith("ECHO_MAX_") and name not in env]:
            del os.environ[name]
        spec = importlib.util.spec_from_file_location(f"echo_server_{id(env)}", SERVER)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    return module


class EchoLimitTest(unittest.TestCase):
    def client(self, **limits):
        return TestClient(load_server(**limits).app)

    def test_echo_within_limits(self):
        response = self.client().post("/echo", json={"message": "hi", "repeats": 3, "delay": 0})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), "hihihi")

    def test_stream_within_limits(self):
        response = self.client().post(
            "/echo", json={"message": "hi", "repeats": 2, "delay": 0, "stream": True})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.text, "data: hi\n\ndata: hi\n\n")

    def test_default_limits_reject_huge_repeats(self):
        response = self.client().post("/echo", json={"message": "x", "repeats": 10**9})
        self.assertEqual(response.status_code, 422)

    def test_rejects_message_over_byte_limit(self):
        client = self.client(ECHO_MAX_MESSAGE_BYTES=4)
        self.assertEqual(client.post("/echo", json={"message": "abcd"}).status_code, 200)
        # Four characters, eight UTF-8 bytes.
        self.assertEqual(client.post("/echo", json={"message": "\u00e9" * 4}).status_code, 422)
        # The error names the field but does not reflect the rejected message.
        response = client.post("/echo", json={"message": "secret-payload"})
        self.assertEqual(response.status_code, 422)
        self.assertNotIn("secret-payload", response.text)

    def test_rejects_response_over_byte_limit(self):
        client = self.client(ECHO_MAX_RESPONSE_BYTES=10)
        self.assertEqual(client.post("/echo", json={"message": "ab", "repeats": 5}).status_code, 200)
        self.assertEqual(client.post("/echo", json={"message": "ab", "repeats": 6}).status_code, 422)
        # Streamed events count their framing too.
        streamed = {"message": "ab", "repeats": 1, "delay": 0, "stream": True}
        self.assertEqual(client.post("/echo", json=streamed).status_code, 200)
        streamed["repeats"] = 2
        self.assertEqual(client.post("/echo", json=streamed).status_code, 422)

    def test_rejects_repeats_over_limit(self):
        client = self.client(ECHO_MAX_REPEATS=3)
        self.assertEqual(client.post("/echo", json={"message": "a", "repeats": 3}).status_code, 200)
        self.assertEqual(client.post("/echo", json={"message": "a", "repeats": 4}).status_code, 422)
        self.assertEqual(client.post("/echo", json={"message": "a", "repeats": -1}).status_code, 422)

    def test_rejects_bad_delays(self):
        client = self.client(ECHO_MAX_DELAY_SECONDS=1)
        self.assertEqual(client.post("/echo", json={"message": "a", "delay": 2}).status_code, 422)
        self.assertEqual(client.post("/echo", json={"message": "a", "delay": -1}).status_code, 422)
        for raw in ("NaN", "Infinity"):
            response = client.post(
                "/echo", content='{"message": "a", "delay": %s}' % raw,
                headers={"Content-Type": "application/json"})
            self.assertEqual(response.status_code, 422, raw)

    def test_rejects_stream_longer_than_limit(self):
        client = self.client(ECHO_MAX_STREAM_SECONDS=1)
        request = {"message": "a", "repeats": 3, "delay": 0.5, "stream": True}
        self.assertEqual(client.post("/echo", json=request).status_code, 422)
        # The same values without streaming sleep once.
        request["stream"] = False
        self.assertEqual(client.post("/echo", json=request).status_code, 200)

    def test_omitted_fields_respect_lowered_limits(self):
        client = self.client(ECHO_MAX_REPEATS=0, ECHO_MAX_DELAY_SECONDS=0)
        # The defaults (one repeat, a short delay) exceed these limits.
        self.assertEqual(client.post("/echo", json={"message": "x", "delay": 0}).status_code, 422)
        self.assertEqual(client.post("/echo", json={"message": "x", "repeats": 0}).status_code, 422)
        response = client.post("/echo", json={"message": "x", "repeats": 0, "delay": 0})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), "")

    def test_rejects_request_body_over_byte_limit(self):
        client = self.client(ECHO_MAX_REQUEST_BYTES=64)
        small = b'{"message": "hi", "delay": 0}'
        response = client.post("/echo", content=small, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 200)
        # An unused field still counts: the body is limited before it is parsed.
        large = b'{"message": "hi", "delay": 0, "pad": "%s"}' % (b"x" * 100)
        response = client.post("/echo", content=large, headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)
        # A chunked body has no Content-Length, so its bytes are counted as they arrive.
        response = client.post("/echo", content=iter([large[:50], large[50:]]),
                               headers={"Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)

    def test_invalid_limit_environment_fails_startup(self):
        for value in ("-1", "nan", "ten"):
            with self.assertRaises(ValueError, msg=value):
                load_server(ECHO_MAX_DELAY_SECONDS=value)


if __name__ == "__main__":
    unittest.main()
