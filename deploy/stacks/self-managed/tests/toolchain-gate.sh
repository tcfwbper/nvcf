#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Runs require-toolchain.sh against fake tools on an isolated PATH.
set -euo pipefail

gate="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/require-toolchain.sh"
work_dir="$(mktemp -d)"
trap 'rm -rf "$work_dir"' EXIT

fail() {
  echo "toolchain-gate: $*" >&2
  exit 1
}

fake_tool() {
  printf '#!%s\nprintf "%%s\\n" %q\n' "$BASH" "$2" >"$bin/$1"
  chmod +x "$bin/$1"
}

supported_tools() {
  bin="$work_dir/$1"
  mkdir -p "$bin"
  fake_tool helm 'v3.21.4+g1f4ba2b'
  fake_tool helmfile 'helmfile version 1.1.9'
  fake_tool yq 'yq (https://github.com/mikefarah/yq/) version v4.47.1'
  fake_tool jq 'jq-1.7.1'
  fake_tool python3 'Python 3.12.3'
}

run_gate() {
  PATH="$bin" "$BASH" "$gate" </dev/null 2>&1
}

expect_failure() {
  local name="$1" expected="$2" output
  if output="$(run_gate)"; then
    fail "$name: gate passed, want failure"
  fi
  [[ $output == *"$expected"* ]] || fail "$name: want '$expected' in output: $output"
}

supported_tools supported
run_gate >/dev/null || fail "supported: gate failed: $(run_gate)"

supported_tools old-yq
fake_tool yq 'yq (https://github.com/mikefarah/yq/) version 4.13.0'
run_gate >/dev/null || fail "old-yq: gate failed: $(run_gate)"

supported_tools helm4
fake_tool helm 'v4.3.1+gc0d08d0'
expect_failure helm4 'Error: Helm version 4.x is not supported.'
expect_failure helm4 'This stack requires Helm 3.x.'

supported_tools no-helm
rm "$bin/helm"
expect_failure no-helm 'Error: helm not found.'

supported_tools helmfile-1.2
fake_tool helmfile 'helmfile version 1.2.0'
expect_failure helmfile-1.2 'Error: Helmfile version 1.2.0 is not supported.'

supported_tools python-yq
fake_tool yq 'yq 3.4.3'
expect_failure python-yq 'Error: unsupported yq'

supported_tools no-jq
rm "$bin/jq"
expect_failure no-jq 'Error: jq not found.'

supported_tools no-python3
rm "$bin/python3"
expect_failure no-python3 'Error: python3 not found.'

echo "toolchain-gate: ok"
