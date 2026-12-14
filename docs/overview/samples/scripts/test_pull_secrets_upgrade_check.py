# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that create-nvcr-pull-secrets.sh keeps the NGC API key off command lines."""

import base64
import json
import os
from pathlib import Path
import pty
import re
import select
import subprocess
import tempfile
import unittest

SCRIPT = Path(__file__).with_name("create-nvcr-pull-secrets.sh")
KEY = "nvapi-synthetic-0123456789"
NAMESPACES = ["cassandra-system", "nats-system", "nvcf", "api-keys", "ess", "sis",
              "vault-system", "nvca-operator", "nvca-system", "nvcf-backend"]

# Record each kubectl call: its arguments, its environment and what it reads on stdin.
KUBECTL_STUB = """#!/usr/bin/env bash
n=$(ls "$RECORD" | wc -l | tr -d ' ')
printf '%s\\n' "$@" > "$RECORD/$n.args"
env > "$RECORD/$n.env"
if [[ "$1" == apply ]]; then cat > "$RECORD/$n.stdin"; else : > "$RECORD/$n.stdin"; fi
if [[ "$1" == create ]]; then printf 'kind: Namespace\\n'; fi
"""


class PullSecretChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.record = self.root / "record"
        self.record.mkdir()
        bin_dir = self.root / "bin"
        bin_dir.mkdir()
        stub = bin_dir / "kubectl"
        stub.write_text(KUBECTL_STUB)
        stub.chmod(0o700)
        self.env = {key: value for key, value in os.environ.items()
                    if key not in ("NGC_API_KEY", "REGISTRY", "REGISTRY_USER", "REGISTRY_PASSWORD")}
        self.env.update(RECORD=str(self.record),
                        PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")

    def calls(self):
        files = sorted(self.record.glob("*.args"), key=lambda path: int(path.stem))
        return [{"args": path.read_text(), "env": path.with_suffix(".env").read_text(),
                 "stdin": path.with_suffix(".stdin").read_text()} for path in files]

    def secrets(self):
        found = {}
        for call in self.calls():
            if "kind: Secret" not in call["stdin"]:
                continue
            namespace = re.search(r"^  namespace: (\S+)$", call["stdin"], re.MULTILINE)[1]
            self.assertIn("type: kubernetes.io/dockerconfigjson", call["stdin"])
            encoded = re.search(r"^  \.dockerconfigjson: (\S+)$", call["stdin"], re.MULTILINE)[1]
            found[namespace] = json.loads(base64.b64decode(encoded))
        return found

    def assert_key_never_leaks(self):
        calls = self.calls()
        self.assertTrue(calls)
        for call in calls:
            self.assertNotIn(KEY, call["args"])
            self.assertNotIn(KEY, call["env"])
            self.assertNotIn(KEY, call["stdin"])

    def assert_secrets_hold_key(self, registry="nvcr.io", user="$oauthtoken"):
        secrets = self.secrets()
        self.assertEqual(sorted(secrets), sorted(NAMESPACES))
        for config in secrets.values():
            self.assertEqual(list(config["auths"]), [registry])
            auth = base64.b64decode(config["auths"][registry]["auth"]).decode()
            self.assertEqual(auth, f"{user}:{KEY}")

    def test_reads_the_key_from_the_environment(self):
        result = subprocess.run(["bash", str(SCRIPT)], env={**self.env, "NGC_API_KEY": KEY},
                                stdin=subprocess.DEVNULL, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_secrets_hold_key()
        self.assert_key_never_leaks()
        self.assertNotIn(KEY, result.stdout + result.stderr)

    def test_uses_another_registry_and_user(self):
        env = {**self.env, "REGISTRY_PASSWORD": KEY, "REGISTRY": "registry.example.com",
               "REGISTRY_USER": "robot", "NGC_API_KEY": "nvapi-not-for-the-mirror"}
        result = subprocess.run(["bash", str(SCRIPT)], env=env,
                                stdin=subprocess.DEVNULL, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_secrets_hold_key("registry.example.com", "robot")
        self.assert_key_never_leaks()

    def test_exported_internal_names_do_not_carry_the_key(self):
        env = {**self.env, "NGC_API_KEY": KEY, "password": "x", "auth": "x",
               "docker_config": "x"}
        result = subprocess.run(["bash", str(SCRIPT)], env=env,
                                stdin=subprocess.DEVNULL, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assert_secrets_hold_key()
        self.assert_key_never_leaks()
        for call in self.calls():
            for name in ("password", "auth", "docker_config"):
                self.assertNotRegex(call["env"], rf"(?m)^{name}=")

    def test_does_not_send_the_ngc_key_to_another_registry(self):
        env = {**self.env, "NGC_API_KEY": KEY, "REGISTRY": "registry.example.com"}
        result = subprocess.run(["bash", str(SCRIPT)], env=env,
                                stdin=subprocess.DEVNULL, text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("REGISTRY_PASSWORD", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_prompts_for_the_key_in_a_terminal(self):
        controller, terminal = pty.openpty()
        self.addCleanup(os.close, controller)
        process = subprocess.Popen(["bash", str(SCRIPT)], env=self.env, stdin=terminal,
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        os.close(terminal)
        self.addCleanup(process.kill)
        # Type the key only after the prompt: turning echo off discards earlier input.
        prompt = b""
        while b"NGC API key:" not in prompt:
            ready = select.select([process.stderr], [], [], 30)[0]
            self.assertTrue(ready, f"no prompt: {prompt!r}")
            chunk = os.read(process.stderr.fileno(), 1024)
            self.assertTrue(chunk, f"no prompt: {prompt!r}")
            prompt += chunk
        os.write(controller, KEY.encode() + b"\n")
        stdout, stderr = process.communicate(timeout=60)
        echoed = b""
        while select.select([controller], [], [], 0)[0]:
            try:
                chunk = os.read(controller, 1024)
            except OSError:
                break
            if not chunk:
                break
            echoed += chunk
        self.assertEqual(process.returncode, 0, (prompt + stderr).decode())
        # Echo is off while the script reads, so the terminal does not show the key.
        self.assertNotIn(KEY.encode(), echoed)
        self.assertNotIn(KEY.encode(), prompt + stdout + stderr)
        self.assert_secrets_hold_key()
        self.assert_key_never_leaks()

    def test_stops_without_a_key_or_a_terminal(self):
        result = subprocess.run(["bash", str(SCRIPT)], env=self.env,
                                stdin=subprocess.DEVNULL, text=True, capture_output=True)
        self.assertEqual(result.returncode, 1)
        self.assertIn("Set NGC_API_KEY", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_no_placeholder_overrides_the_key(self):
        text = SCRIPT.read_text(encoding="utf-8")
        self.assertNotIn("<your-ngc-api-key>", text)
        self.assertNotRegex(text, r"--docker-password")


if __name__ == "__main__":
    unittest.main()
