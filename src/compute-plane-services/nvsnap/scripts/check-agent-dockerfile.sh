#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# The agent image is built whole from docker/agent/Dockerfile, so its CRIU and
# gpushare always come from the same commit as its Go agent. This fails when:
#   - another Dockerfile under docker/agent/ could build an agent or a base
#     (an image on a published base shipped an old gpushare and CRIU with a
#     current agent: the release pipeline built only the app layer);
#   - the Dockerfile's default BASE_IMAGE is anything but its own base stage;
#   - the CRIU fork and commit it fetches differ from scripts/versions.sh.
#
#   scripts/check-agent-dockerfile.sh
set -euo pipefail

root="$(cd "$(dirname "$0")/.." && pwd)"
df="$root/docker/agent/Dockerfile"
fail() { echo "check-agent-dockerfile: $*" >&2; exit 1; }

[ -f "$df" ] || fail "docker/agent/Dockerfile is missing"
others="$(find "$root/docker/agent" -maxdepth 1 -type f -name 'Dockerfile*' ! -name Dockerfile -printf '%f\n')"
[ -z "$others" ] || fail "only docker/agent/Dockerfile may build the agent; found: $others"

base="$(sed -n 's/^ARG BASE_IMAGE=//p' "$df")"
[ "$base" = base ] || fail "ARG BASE_IMAGE must default to the base stage ('base'), not '$base'"
grep -q '^FROM ubuntu:22.04 AS base$' "$df" || fail "no 'FROM ubuntu:22.04 AS base' stage"
grep -q '^FROM \${BASE_IMAGE}$' "$df" || fail "the final stage must be 'FROM \${BASE_IMAGE}'"

# shellcheck disable=SC1091
. "$root/scripts/versions.sh"
repo="$(sed -n 's/^ARG NVSNAP_CRIU_REPO=//p' "$df")"
ref="$(sed -n 's/^ARG NVSNAP_CRIU_REF=//p' "$df")"
[ "$repo" = "$NVSNAP_CRIU_REPO" ] || fail "ARG NVSNAP_CRIU_REPO=$repo, scripts/versions.sh has $NVSNAP_CRIU_REPO (run: scripts/build-agent.sh sync-versions)"
[ "$ref" = "$NVSNAP_CRIU_REF" ] || fail "ARG NVSNAP_CRIU_REF=$ref, scripts/versions.sh has $NVSNAP_CRIU_REF (run: scripts/build-agent.sh sync-versions)"
[[ "$ref" =~ ^[0-9a-f]{40}$ ]] || fail "NVSNAP_CRIU_REF must be a full commit id, not '$ref'"

echo "check-agent-dockerfile: ok"
