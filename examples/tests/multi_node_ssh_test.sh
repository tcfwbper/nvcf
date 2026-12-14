#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Check key-only SSH for a multi-node sample without a GPU or a cluster.
#
#   multi_node_ssh_test.sh CONTAINER_DIR CHART_DIR [BASE_IMAGE]
#
# Renders the chart twice, then runs the sample's sshd_config, nvcf_ssh_setup
# and ssh_helper in small containers on a private Docker network. It checks
# that a pod logs in to another with the rendered key, and that sshd refuses
# passwords, other keys and hosts that present another host key.
set -euo pipefail

if [[ $# -lt 2 ]]; then
    echo "usage: $0 CONTAINER_DIR CHART_DIR [BASE_IMAGE]" >&2
    exit 2
fi
container_dir="$(cd "$1" && pwd)"
chart_dir="$(cd "$2" && pwd)"
base_image="${3:-ubuntu:22.04}"

run_id="nvcf-ssh-test-$$-${RANDOM}"
group="mn"
headless="mn-headless"
work="$(mktemp -d)"
containers=()

cleanup() {
    local name
    for name in "${containers[@]}"; do
        docker rm -f "$name" >/dev/null 2>&1 || true
    done
    docker network rm "$run_id" >/dev/null 2>&1 || true
    docker image rm "$run_id" >/dev/null 2>&1 || true
    rm -rf "$work"
}
[[ -n "${KEEP:-}" ]] || trap cleanup EXIT

fail() {
    echo "FAIL: $*" >&2
    exit 1
}

pass() {
    echo "ok: $*"
}

# Static checks on the image recipe.
dockerfile="$container_dir/Dockerfile"
grep -q 'nvcf_ssh_setup check' "$dockerfile" || fail "Dockerfile does not check the sshd configuration"
grep -q 'rm -f /etc/ssh/ssh_host_\*' "$dockerfile" || fail "Dockerfile keeps the package host keys"
if grep -Eq 'passwd -d|PermitEmptyPasswords yes|PermitRootLogin yes' "$dockerfile"; then
    fail "Dockerfile still allows password or empty-password login"
fi
grep -q 'nvcf_ssh_setup install' "$container_dir/run.sh" || fail "run.sh does not install the SSH keys"
if grep -rq 'StrictHostKeyChecking=\(no\|accept-new\)' "$container_dir"; then
    fail "a container file turns off host key checking"
fi
pass "image recipe is key-only"

# Render the chart twice: each render must carry its own keys.
render() {
    local out="$1"
    mkdir -p "$out"
    helm template ssh-test "$chart_dir" --show-only templates/statefulset.yaml > "$out/manifest.yaml"
    for key in id_ecdsa ssh_host_ecdsa_key; do
        awk -v key="$key" '$1 == key ":" { print $2 }' "$out/manifest.yaml" | base64 -d > "$out/$key"
        [[ -s "$out/$key" ]] || fail "render has no $key"
        chmod 600 "$out/$key"
    done
    grep -q 'mountPath: /etc/nvcf-ssh' "$out/manifest.yaml" || fail "pod does not mount the keys"
    secret_names "$out/manifest.yaml" > "$out/secret-names"
    [[ "$(wc -l < "$out/secret-names" | tr -d ' ')" == 2 && "$(sort -u "$out/secret-names" | wc -l | tr -d ' ')" == 1 ]] \
        || fail "the pod does not mount the Secret this render creates"
}
# The Secret's own name, then the name the pod template mounts.
secret_names() {
    awk '/^kind: Secret$/ { secret = 1 } secret && $1 == "name:" { print $2; secret = 0 }
         $1 == "secretName:" { print $2 }' "$1"
}
render "$work/a"
render "$work/b"
cmp -s "$work/a/id_ecdsa" "$work/b/id_ecdsa" && fail "two renders share a client key"
cmp -s "$work/a/ssh_host_ecdsa_key" "$work/b/ssh_host_ecdsa_key" && fail "two renders share a host key"
cmp -s "$work/a/secret-names" "$work/b/secret-names" && fail "two renders share a Secret name"
pass "each render has its own keys and Secret name"

# An impostor presents another render's host key but accepts this render's client key.
mkdir -p "$work/impostor"
cp "$work/a/id_ecdsa" "$work/impostor/id_ecdsa"
cp "$work/b/ssh_host_ecdsa_key" "$work/impostor/ssh_host_ecdsa_key"

cat > "$work/Dockerfile" <<DOCKERFILE
FROM $base_image
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        openssh-client openssh-server && rm -rf /var/lib/apt/lists/*
COPY sshd_config /etc/ssh/sshd_config
COPY nvcf_ssh_setup ssh_helper /usr/local/bin/
RUN chmod 755 /usr/local/bin/nvcf_ssh_setup /usr/local/bin/ssh_helper && \
    rm -f /etc/ssh/ssh_host_* && \
    nvcf_ssh_setup check
DOCKERFILE
cp "$container_dir/sshd_config" "$container_dir/nvcf_ssh_setup" "$container_dir/ssh_helper" "$work/"
docker build -q -t "$run_id" "$work" >/dev/null
pass "test image builds and passes nvcf_ssh_setup check on $base_image"

docker network create "$run_id" >/dev/null

# Like run.sh, each container suppresses the login message before it installs the keys.
start() {
    local index="$1" keys="$2" command="$3" name="$run_id-$1"
    docker run -d --name "$name" --network "$run_id" \
        --hostname "$group-$index" \
        --network-alias "$group-$index" --network-alias "$group-$index.$headless" \
        -e REPLICA_GROUP="$group" -e HEADLESS_SERVICE_NAME="$headless" \
        -v "$keys:/etc/nvcf-ssh:ro" \
        "$run_id" bash -c "touch ~/.hushlogin && nvcf_ssh_setup install && $command" >/dev/null
    containers+=("$name")
}
start 0 "$work/a" "sleep infinity"
start 1 "$work/a" "exec /usr/sbin/sshd -D -e"
start 2 "$work/impostor" "exec /usr/sbin/sshd -D -e"

on_head() { docker exec "$run_id-0" "$@"; }

for _ in $(seq 1 30); do
    if on_head ssh_helper "$group-1" hostname >/dev/null 2>&1; then
        break
    fi
    sleep 1
done
# The impostor must be listening too, so that its check below fails on the host key.
for _ in $(seq 1 30); do
    if [[ -n "$(on_head ssh-keyscan -T 2 "$group-2" 2>/dev/null)" ]]; then
        break
    fi
    sleep 1
done
[[ -n "$(on_head ssh-keyscan -T 2 "$group-2" 2>/dev/null)" ]] || fail "the impostor's sshd is not listening"
[[ "$(on_head ssh_helper "$group-1" hostname)" == "$group-1" ]] || fail "ssh_helper cannot reach the worker"
[[ "$(on_head ssh "$group-1" hostname)" == "$group-1" ]] || fail "ssh by short host name fails"
pass "the head logs in to the worker with the rendered key"

# ssh ends its debug lines with a carriage return.
auth_methods="$(on_head ssh -v -o BatchMode=yes -o PubkeyAuthentication=no "$group-1.$headless" true 2>&1 | tr -d '\r' || true)"
grep -q 'Authentications that can continue: publickey$' <<<"$auth_methods" \
    || fail "sshd offers more than public key authentication"
if grep -q 'Authentications that can continue:.*password' <<<"$auth_methods"; then
    fail "sshd offers password authentication"
fi
pass "sshd offers public key authentication only"

on_head ssh-keygen -q -t ecdsa -N '' -f /tmp/other_key
# Skip the client config so that only the other key is offered.
if on_head ssh -F /dev/null -o BatchMode=yes -o IdentitiesOnly=yes -i /tmp/other_key \
        -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
        "root@$group-1.$headless" true 2>/dev/null; then
    fail "sshd accepts a key from outside the render"
fi
pass "sshd refuses another key"

shadow="$(docker exec "$run_id-1" awk -F: '$1 == "root" { print $2 }' /etc/shadow)"
[[ -n "$shadow" ]] || fail "root has an empty password"
pass "root has no empty password"

if impostor="$(on_head ssh_helper "$group-2" hostname 2>&1)"; then
    fail "the head logs in to a host with another host key"
fi
grep -q 'Host key verification failed' <<<"$impostor" || fail "unexpected impostor error: $impostor"
pass "the head refuses a host that presents another host key"

echo "PASS: key-only SSH for $(basename "$(dirname "$container_dir")")"
