#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Fails fast when a tool the stack tests need is missing or unsupported, so an
# unsupported Helm does not surface later as a Helmfile render panic. Never
# prompts. Uses only shell builtins so tests can run it against fake tools.
set -euo pipefail

status=0

report() {
  printf 'Error: %s\n' "$1" >&2
  shift
  if (($#)); then
    printf '%s\n' "$@" >&2
  fi
  status=1
}

use_make='Run the tests with "make -C deploy/stacks/self-managed test", which puts the pinned toolchain first on PATH.'

if ! command -v helm >/dev/null; then
  report "helm not found." "This stack requires Helm 3.x." "$use_make"
else
  helm_version="$(helm version --short 2>/dev/null || true)"
  if [[ ! $helm_version =~ ^v([0-9]+)\. ]]; then
    report "could not determine the Helm version from: '$helm_version'." "$use_make"
  elif [[ ${BASH_REMATCH[1]} != 3 ]]; then
    report "Helm version ${BASH_REMATCH[1]}.x is not supported." \
      "This stack requires Helm 3.x." \
      "$use_make"
  fi
fi

if ! command -v helmfile >/dev/null; then
  report "helmfile not found." "This stack requires Helmfile 1.1.x." "$use_make"
else
  helmfile_version="$(helmfile --version 2>/dev/null || true)"
  if [[ ! $helmfile_version =~ ([0-9]+)\.([0-9]+)\.[0-9]+ ]]; then
    report "could not determine the Helmfile version from: '$helmfile_version'." "$use_make"
  elif [[ ${BASH_REMATCH[1]}.${BASH_REMATCH[2]} != 1.1 ]]; then
    report "Helmfile version ${BASH_REMATCH[0]} is not supported." \
      "This stack requires Helmfile 1.1.x. Helmfile 1.2.0+ processes helmfile.d/ in parallel and breaks release ordering." \
      "$use_make"
  fi
fi

if ! command -v yq >/dev/null; then
  report "yq not found." "Install yq v4 from https://github.com/mikefarah/yq."
elif [[ ! $(yq --version 2>/dev/null || true) =~ version\ v?4\. ]]; then
  report "unsupported yq: '$(yq --version 2>&1 || true)'." \
    "The stack tests require yq v4 from https://github.com/mikefarah/yq."
fi

if ! command -v jq >/dev/null; then
  report "jq not found." "Install jq from https://jqlang.org."
fi

if ! command -v python3 >/dev/null; then
  report "python3 not found." "Install Python 3."
fi

exit "$status"
