#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Create the image pull secret in each NVCF namespace.
#
# Uses nvcr.io and the $oauthtoken user name by default. For another registry,
# set REGISTRY to its host and REGISTRY_USER to its user name.
#
# Reads the password from REGISTRY_PASSWORD. For nvcr.io, NGC_API_KEY also
# works. When neither is set and the script runs in a terminal, it prompts
# without echoing. An NGC key is never sent to another registry. The password
# is never passed as a command-line argument, and child processes do not
# inherit it.
set -euo pipefail

namespaces=(cassandra-system nats-system nvcf api-keys ess sis vault-system
            nvca-operator nvca-system nvcf-backend)

# A variable the caller exported keeps that attribute when assigned here, so
# clear the ones that will hold the password before using them.
unset password auth docker_config
registry_user="${REGISTRY_USER:-\$oauthtoken}"
registry="${REGISTRY:-nvcr.io}"
password="${REGISTRY_PASSWORD:-}"
prompt="Password for $registry: "
if [[ "$registry" == nvcr.io ]]; then
  password="${password:-${NGC_API_KEY:-}}"
  prompt="NGC API key: "
fi
unset NGC_API_KEY REGISTRY_PASSWORD
if [[ -z "$password" && -t 0 ]]; then
  read -r -s -p "$prompt" password
  echo >&2
fi
if [[ -z "$password" ]]; then
  echo "Set NGC_API_KEY (REGISTRY_PASSWORD for another registry), or run this script in a terminal to enter it." >&2
  exit 1
fi

# printf is a shell builtin: the password reaches base64 on stdin, not in argv.
auth="$(printf '%s:%s' "$registry_user" "$password" | base64 | tr -d '\n')"
docker_config="$(printf '{"auths":{"%s":{"auth":"%s"}}}' "$registry" "$auth" | base64 | tr -d '\n')"

for ns in "${namespaces[@]}"; do
  kubectl create namespace "$ns" --dry-run=client -o yaml | kubectl apply -f -
done

for ns in "${namespaces[@]}"; do
  printf '%s\n' \
    'apiVersion: v1' \
    'kind: Secret' \
    'metadata:' \
    '  name: nvcr-pull-secret' \
    "  namespace: $ns" \
    'type: kubernetes.io/dockerconfigjson' \
    'data:' \
    "  .dockerconfigjson: $docker_config" | kubectl apply -f -
done
