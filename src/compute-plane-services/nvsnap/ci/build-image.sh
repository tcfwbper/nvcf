#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Build + push one nvsnap image, idempotently.
#
#   ci/build-image.sh <component>
#
# <component> is one of:
#   base server blobstore l2-wait        # self-contained / CRIU
#   agent                                # base and Go binaries, one commit
#
# Tags come from scripts/versions.sh (the single source of truth). The
# build is idempotent: if the target tag already exists in the registry
# the build is skipped, so re-running a pipeline is cheap and bumping a
# version in versions.sh is what triggers a real (re)build — matching
# CLAUDE.md rule 19 (never reuse a tag on rebuild).
#
# Env knobs:
#   BUILDER   build tool — "buildah" (CI default) or "docker" (local).
#   PUSH      push after build (default 1; set 0 to build only, e.g. local test).
#   NO_SKIP   set 1 to force a rebuild even if the tag exists.
set -euo pipefail

COMPONENT="${1:?usage: build-image.sh <component>}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
# shellcheck disable=SC1091
. scripts/versions.sh

BUILDER="${BUILDER:-buildah}"
PUSH="${PUSH:-1}"
REG="$NVSNAP_REGISTRY"

# bud: thin alias over the chosen builder's build verb.
bud() { if [ "$BUILDER" = "buildah" ]; then "$BUILDER" bud "$@"; else "$BUILDER" build "$@"; fi; }

# exists: does this tag already live in the registry?
exists() { "$BUILDER" pull "$1" >/dev/null 2>&1; }

# push_img: push unless PUSH=0.
push_img() { [ "$PUSH" = "1" ] && "$BUILDER" push "$1" || echo "[build-image] PUSH=0, not pushing $1"; }

# guard_ref: fail loud if a fork ref isn't pinned (don't guess a branch).
guard_ref() { [ -n "$2" ] || { echo "[build-image] $1 is unset — pin the fork ref in scripts/versions.sh" >&2; exit 2; }; }

build() {
    local img="$1"; shift
    if [ "${NO_SKIP:-0}" != "1" ] && exists "$img"; then
        echo "[build-image] $img already exists; skipping."
        return 0
    fi
    echo "[build-image] building $img"
    bud "$@" -t "$img" .
    push_img "$img"
}

case "$COMPONENT" in

  # ── self-contained Go images (context = repo root) ──────────────────
  server)
    build "$REG/nvsnap-server:$NVSNAP_SERVER_VERSION" \
        -f docker/Dockerfile.server --build-arg VERSION="$NVSNAP_SERVER_VERSION"
    ;;
  blobstore)
    build "$REG/nvsnap-blobstore:$NVSNAP_BLOBSTORE_VERSION" \
        -f docker/nvsnap-blobstore/Dockerfile --build-arg VERSION="$NVSNAP_BLOBSTORE_VERSION"
    ;;
  l2-wait)
    build "$REG/nvsnap-l2-wait:$NVSNAP_L2WAIT_VERSION" \
        -f docker/nvsnap-l2-wait/Dockerfile
    ;;

  # ── base: the agent image's base stages (docker/agent/Dockerfile) ──
  base)
    base_img="$REG/nvsnap-agent-base:$NVSNAP_BASE_VERSION"
    if [ "${NO_SKIP:-0}" != "1" ] && exists "$base_img"; then
        echo "[build-image] $base_img already exists; skipping."; exit 0
    fi
    guard_ref NVSNAP_CRIU_REF "$NVSNAP_CRIU_REF"
    bud -f docker/agent/Dockerfile --target base \
        --build-arg NVSNAP_CRIU_REPO="$NVSNAP_CRIU_REPO" --build-arg NVSNAP_CRIU_REF="$NVSNAP_CRIU_REF" \
        -t "$base_img" .
    push_img "$base_img"
    ;;

  # ── agent: base and Go binaries from this commit (context = nvsnap root) ──
  # The whole image, as the release pipeline builds it: its CRIU and gpushare
  # come from this tree, never from a published base.
  agent)
    img="$REG/nvsnap-agent:$NVSNAP_APP_VERSION"
    if [ "${NO_SKIP:-0}" != "1" ] && exists "$img"; then echo "[build-image] $img exists; skipping."; exit 0; fi
    guard_ref NVSNAP_CRIU_REF "$NVSNAP_CRIU_REF"
    bud -f docker/agent/Dockerfile \
        --build-arg NVSNAP_CRIU_REPO="$NVSNAP_CRIU_REPO" --build-arg NVSNAP_CRIU_REF="$NVSNAP_CRIU_REF" \
        --build-arg APP_VERSION="$NVSNAP_APP_VERSION" \
        -t "$img" .
    push_img "$img"
    ;;


  *)
    echo "unknown component: $COMPONENT" >&2
    exit 2
    ;;
esac
