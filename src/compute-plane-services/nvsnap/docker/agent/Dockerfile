# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# NVSNAP agent image, built whole from this tree.
#
# One Dockerfile for every builder (the release pipeline, ci/build-image.sh,
# scripts/build-agent.sh), with the nvsnap directory as its context. The base
# stages build CRIU, the gpushare libraries and the cuda-checkpoint CLI; the
# final stage adds the Go binaries. A default build builds both from the same
# commit, so a release can never pair the agent with an older CRIU or gpushare.
#
#   docker build -f docker/agent/Dockerfile .                 # the image
#   docker build -f docker/agent/Dockerfile --target base .   # the base only
#   docker build -f docker/agent/Dockerfile \
#       --build-arg BASE_IMAGE=<base built from this tree> .  # local iteration
#
# BASE_IMAGE names the stage the final image builds on: "base" (below) by
# default, or a prebuilt base, which must carry /criu-bundle/BASE_BUILD_INFO.
ARG BASE_IMAGE=base

# nvsnap-cuda-checkpoint: our own cuda-checkpoint CLI, built from source on
# the public CUDA driver checkpoint API (cuCheckpointProcess*). Replaces the
# previously committed NVIDIA prebuilt binary: buildable for x86-64 AND arm64
# (NVIDIA publishes x86-64 only), and extensible (r580 gpuPairs migration,
# lock timeouts). Requires driver 570+ on the node at runtime. The CUDA devel
# image supplies cuda.h and the libcuda link stub; at runtime the wrapper
# points LD_LIBRARY_PATH at the node's real driver libcuda.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04 AS cuda-cli-builder
COPY docker/agent/nvsnap-cuda-checkpoint.c /src/nvsnap-cuda-checkpoint.c
RUN gcc -O2 -o /src/nvsnap-cuda-checkpoint /src/nvsnap-cuda-checkpoint.c \
        -I/usr/local/cuda/include -L/usr/local/cuda/lib64/stubs -lcuda && \
    strings /src/nvsnap-cuda-checkpoint | grep -q "nvsnap-cuda-checkpoint" \
        || (echo "provenance marker missing" && exit 1)

# gpushare: libnvsnap_gpushare.so, an LD_PRELOAD shim that releases and
# re-maps GPU memory shared between a workload's processes (NCCL P2P and NVLS,
# CUDA IPC, page-locked host memory) around a CUDA checkpoint, and
# nvsnap-gpu-suspend, which drives it. Both run inside workload containers,
# so they are built against an old glibc (Rocky Linux 8): they then load in
# any image with glibc 2.17 or later. They need only the CUDA 13 driver API
# header (CUcheckpointGpuPair) and NVML's (the memory guard); libcuda and
# libnvidia-ml are the workload's, at run time.
# The header is the same on every architecture: it is taken from the build
# machine's image, whose include path resolves (the arm64 image's links point
# at the x86_64 target and cannot be read when building for arm64).
FROM --platform=$BUILDPLATFORM nvidia/cuda:13.0.3-devel-ubuntu22.04 AS cuda-headers
FROM rockylinux:8 AS gpushare-builder
RUN dnf -y install gcc make rdma-core-devel ucx-devel && dnf clean all
COPY --from=cuda-headers /usr/local/cuda/include/cuda.h /cuda/include/cuda.h
COPY --from=cuda-headers /usr/local/cuda/include/nvml.h /cuda/include/nvml.h
# Sources only: binaries from a local build would look up to date to make
# and end up in the image, possibly for the wrong architecture.
COPY docker/agent/gpushare/Makefile docker/agent/gpushare/*.c docker/agent/gpushare/*.h docker/agent/gpushare/*.map /src/gpushare/
RUN make -C /src/gpushare CUDA_INC=/cuda/include && \
    (cd /src/gpushare && cat Makefile *.c *.h *.map | sha256sum | cut -c1-64) > /src/gpushare/SOURCE_SHA256

# CRIU source: the fork at the commit scripts/versions.sh pins
# (NVSNAP_CRIU_REPO, NVSNAP_CRIU_REF; scripts/check-agent-dockerfile.sh keeps
# the defaults below equal to it). Checked out by commit, so the build cannot
# drift with a branch. A local build may replace this stage with a checkout:
# --build-context criu-src=<dir> (scripts/build-agent.sh).
FROM ubuntu:22.04 AS criu-fetch
ARG NVSNAP_CRIU_REPO=https://github.com/balajinvda/criu.git
ARG NVSNAP_CRIU_REF=27fddf7030a77516e873be55c02401cb94ccc44b
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates && rm -rf /var/lib/apt/lists/*
RUN git init -q /criu-src && \
    git -C /criu-src fetch --depth 1 "$NVSNAP_CRIU_REPO" "$NVSNAP_CRIU_REF" && \
    git -C /criu-src checkout -q FETCH_HEAD && \
    test "$(git -C /criu-src rev-parse HEAD)" = "$NVSNAP_CRIU_REF" && \
    echo "$NVSNAP_CRIU_REF" > /criu-src/.criu-ref && \
    rm -rf /criu-src/.git
FROM scratch AS criu-src
COPY --from=criu-fetch /criu-src/ /

FROM ubuntu:22.04 AS criu-builder

# Install build dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    pkg-config \
    python3 \
    python3-pip \
    python3-protobuf \
    libprotobuf-dev \
    libprotobuf-c-dev \
    protobuf-c-compiler \
    protobuf-compiler \
    libnet1-dev \
    libnl-3-dev \
    libnl-genl-3-dev \
    libcap-dev \
    libgnutls28-dev \
    libselinux1-dev \
    libnftables-dev \
    libdrm-dev \
    uuid-dev \
    zstd \
    asciidoctor \
    xmlto \
    libbsd-dev \
    liblz4-dev \
    git \
    patchelf \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy and build CRIU with io_uring fixes
COPY --from=criu-src / /criu-src
WORKDIR /criu-src
# The commit built ("local" for a checkout passed as the criu-src context).
RUN mkdir -p /criu-install && (cat .criu-ref 2>/dev/null || echo local) > /criu-install/criu-ref
RUN make -j$(nproc)
# Install CRIU binary and crit/pycriu tools
RUN mkdir -p /criu-install/usr/local/sbin /criu-install/usr/local/lib/criu && \
    cp criu/criu /criu-install/usr/local/sbin/criu && \
    cp plugins/cuda/cuda_plugin.so /criu-install/usr/local/lib/criu/ 2>/dev/null || true
# Package pycriu + crit source for installation in final image
RUN cp -r lib crit /criu-install/

# Create portable bundle
RUN mkdir -p /criu-bundle/lib /criu-bundle/plugins && \
    cp /criu-install/usr/local/sbin/criu /criu-bundle/criu && \
    strip /criu-bundle/criu && \
    # Copy required shared libraries
    ldd /criu-bundle/criu | grep "=> /" | awk '{print $3}' | xargs -I {} cp {} /criu-bundle/lib/ && \
    # The dynamic loader of this architecture (x86-64 or aarch64); its
    # name is recorded for the wrapper below.
    LD="$(ldd /criu-bundle/criu | awk '/ld-linux/ {print $1}' | head -1)" && \
    cp "$LD" /criu-bundle/lib/ && \
    basename "$LD" > /criu-bundle/lib/.ld-name && \
    # Copy CRIU plugins
    cp -r /criu-install/usr/local/lib/criu/* /criu-bundle/plugins/ 2>/dev/null || true && \
    # Make CRIU self-contained: pin its dynamic loader and rpath to the bundle.
    # Without this, CRIU exec'd inside a placeholder mntns picks up the
    # placeholder image's own dynamic loader, whose glibc ABI may
    # not match /criu-bundle/lib/libc.so.6 — leading to silent segfaults.
    # Patching PT_INTERP + RUNPATH in the criu binary makes it use the
    # bundle's loader/libs regardless of the surrounding container's libc.
    patchelf --set-interpreter "/criu-bundle/lib/$(cat /criu-bundle/lib/.ld-name)" \
             --set-rpath /criu-bundle/lib /criu-bundle/criu

# CRIU saves and restores tmpfs contents by running tar with zstd (gzip for
# images made without it) from PATH, and the agent's restore replay runs tar
# and mkdir. At restore both run inside the placeholder, whose image may have
# no tar (distroless) or a tar without GNU options (busybox). Bundle GNU tar,
# zstd, gzip and mkdir, pinned to the bundle's loader and libraries like criu.
RUN set -e; \
    for bin in tar zstd gzip mkdir; do \
        src="$(command -v $bin)"; \
        cp "$src" /criu-bundle/$bin; \
        ldd "$src" | awk '/=> \// {print $3}' | xargs -r -I {} cp -n {} /criu-bundle/lib/; \
        patchelf --set-interpreter "/criu-bundle/lib/$(cat /criu-bundle/lib/.ld-name)" \
                 --set-rpath /criu-bundle/lib /criu-bundle/$bin; \
    done

# Make the bundle fully self-contained via per-library RPATH. DT_RUNPATH on
# the criu binary is NOT inherited by its libraries' own dependencies, so a
# transitive dep (e.g. libnftables -> libmnl) would not resolve from the bundle
# without an external LD_LIBRARY_PATH=/criu-bundle/lib. That env var is then
# inherited by every child criu spawns -- including cuda-checkpoint, which must
# use the *target container's* glibc; on a newer-glibc image it aborts with
# "GLIBC_2.xx not found". Setting RPATH=$ORIGIN on each bundled library lets the
# loader find siblings in the same dir, so criu runs with no LD_LIBRARY_PATH at
# all and nothing leaks into cuda-checkpoint. Plugins live one dir over.
RUN set -e; \
    for so in /criu-bundle/lib/*.so*; do \
        [ -f "$so" ] || continue; \
        case "$so" in */ld-linux*) continue;; esac; \
        patchelf --set-rpath '$ORIGIN' "$so"; \
    done; \
    for so in /criu-bundle/plugins/*.so; do \
        [ -f "$so" ] || continue; \
        patchelf --set-rpath '$ORIGIN/../lib' "$so"; \
    done

# Create CRIU wrapper for portable execution
RUN echo '#!/bin/bash' > /criu-bundle/criu-wrapper && \
    echo 'DIR="$(dirname "$(readlink -f "$0")")"' >> /criu-bundle/criu-wrapper && \
    echo 'LD="$DIR/lib/$(cat "$DIR/lib/.ld-name")"' >> /criu-bundle/criu-wrapper && \
    echo 'exec "$LD" --library-path "$DIR/lib" "$DIR/criu" "$@" 2>/dev/null || exec "$DIR/criu" "$@"' >> /criu-bundle/criu-wrapper && \
    chmod +x /criu-bundle/criu-wrapper

# Create static no-op iptables-restore shims (CRIU calls these during network restore)
RUN printf '#include <stdlib.h>\nint main(){return 0;}\n' > /tmp/true.c && \
    gcc -static -O2 -s -o /criu-bundle/iptables-restore /tmp/true.c && \
    cp /criu-bundle/iptables-restore /criu-bundle/ip6tables-restore && \
    chmod +x /criu-bundle/iptables-restore /criu-bundle/ip6tables-restore

# Base: everything but the Go binaries. A default build continues from this
# stage, so the image's CRIU and gpushare are always built from the same
# commit as its agent.
FROM ubuntu:22.04 AS base

# Install runtime dependencies only
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    util-linux \
    procps \
    iproute2 \
    iptables \
    libnftables1 \
    libnet1 \
    libnl-3-200 \
    libprotobuf-c1 \
    libbsd0 \
    python3 \
    python3-pip \
    python3-protobuf \
    strace \
    lz4 \
    && rm -rf /var/lib/apt/lists/*

# Create directories
RUN mkdir -p /var/lib/nvsnap/checkpoints /criu-bundle

# Copy CRIU bundle from builder
COPY --from=criu-builder /criu-bundle/ /criu-bundle/

# Install pycriu + crit (CRIU image inspection tools)
COPY --from=criu-builder /criu-install/lib /tmp/criu-lib
COPY --from=criu-builder /criu-install/crit /tmp/criu-crit
RUN pip3 install --no-cache-dir /tmp/criu-lib /tmp/criu-crit && \
    rm -rf /tmp/criu-lib /tmp/criu-crit

# Copy lz4 into bundle so restore pods get it via get-criu init container
RUN cp /usr/bin/lz4 /criu-bundle/lz4

# cuda-checkpoint: our source-built CLI (see cuda-cli-builder stage above);
# the wrapper below execs it as /criu-bundle/cuda-checkpoint.real.
COPY --from=cuda-cli-builder /src/nvsnap-cuda-checkpoint /criu-bundle/cuda-checkpoint.real
# Wrapper is checked into the repo (single source of truth — see CLAUDE.md
# rule 13). Composes LD_LIBRARY_PATH from runtime-discovered $NVSNAP_CUDA_LIB_DIR
# (set by the nvsnap-agent) + a fallback list of known driver layouts.
COPY docker/agent/cuda-checkpoint-wrapper.sh /criu-bundle/cuda-checkpoint
RUN chmod +x /criu-bundle/cuda-checkpoint

# gpushare (see gpushare-builder above).
COPY --from=gpushare-builder /src/gpushare/libnvsnap_gpushare.so /src/gpushare/nvsnap-gpu-suspend \
    /src/gpushare/libnvsnap_ibv.so /criu-bundle/

# What this base was built from: the CRIU commit and a hash of the gpushare
# sources. The final stage refuses a base without it, and a release check
# compares it with the tree (scripts/check-agent-dockerfile.sh).
COPY --from=gpushare-builder /src/gpushare/SOURCE_SHA256 /tmp/gpushare-src
COPY --from=criu-builder /criu-install/criu-ref /tmp/criu-ref
RUN printf 'criu_ref=%s\ngpushare_src_sha256=%s\n' "$(cat /tmp/criu-ref)" "$(cat /tmp/gpushare-src)" \
        > /criu-bundle/BASE_BUILD_INFO && \
    rm -f /tmp/gpushare-src /tmp/criu-ref && cat /criu-bundle/BASE_BUILD_INFO

# Make everything executable
RUN chmod +x /criu-bundle/*

# Configure library path
# ldconfig segfaults under qemu-user when cross-building arm64. The bundle
# does not depend on the cache: criu carries an rpath to /criu-bundle/lib and
# criu-wrapper passes --library-path. The version check below proves it.
RUN echo "/criu-bundle/lib" > /etc/ld.so.conf.d/criu.conf && \
    (ldconfig || ldconfig.real || echo "ldconfig failed; bundle uses rpath")

# Verify CRIU and crit work
RUN echo "=== CRIU version ===" && /criu-bundle/criu --version && \
    /criu-bundle/tar --version | head -1 && /criu-bundle/gzip --version | head -1 && \
    /criu-bundle/zstd --version && \
    /criu-bundle/mkdir --version | head -1 && \
    echo "=== crit version ===" && python3 -m crit --version

# Labels
LABEL org.opencontainers.image.title="NVSNAP Agent Base"
LABEL org.opencontainers.image.description="Base image with CRIU and system dependencies"

# ============================================================================
# Stage 1: Build Go binaries
# ============================================================================
# Go binaries cross-compile natively on the build host for the target
# architecture (amd64 system nodes, arm64 Grace GPU nodes).
FROM --platform=$BUILDPLATFORM golang:1.26.10-bookworm AS go-builder
ARG TARGETARCH

WORKDIR /app
COPY go.mod go.sum ./
RUN go mod download

COPY . .
RUN CGO_ENABLED=0 GOOS=linux GOARCH=${TARGETARCH} go build -ldflags="-s -w" -o /bin/nvsnap-agent ./cmd/agent
RUN CGO_ENABLED=0 GOOS=linux GOARCH=${TARGETARCH} go build -ldflags="-s -w" -o /bin/nvsnap-mount-prep ./cmd/nvsnap-mount-prep
RUN CGO_ENABLED=0 GOOS=linux GOARCH=${TARGETARCH} go build -ldflags="-s -w" -o /bin/nvsnap-rootfs-restore ./cmd/nvsnap-rootfs-restore
RUN CGO_ENABLED=0 GOOS=linux GOARCH=${TARGETARCH} go build -ldflags="-s -w" -o /bin/nvsnap-helper ./cmd/nvsnap-helper

# nvsnap-idle (cmd/nvsnap-idle/c) is C, built static for the target platform
# itself; the image's gcc runs under emulation for a foreign one.
FROM golang:1.25-bookworm AS idle-builder
COPY cmd/nvsnap-idle/c/nvsnap-idle.c /src/nvsnap-idle.c
RUN gcc -static -Os -Wall -Wextra -Werror -o /bin/nvsnap-idle /src/nvsnap-idle.c && strip /bin/nvsnap-idle

# ============================================================================
# Final image: the Go binaries on the base (the base stage above unless
# BASE_IMAGE names a prebuilt one for local iteration).
# ============================================================================
FROM ${BASE_IMAGE}

# A base built from this Dockerfile records what it was built from; an older
# published base does not, and is refused.
RUN test -s /criu-bundle/BASE_BUILD_INFO || \
    (echo "the base image has no /criu-bundle/BASE_BUILD_INFO: it predates docker/agent/Dockerfile; build the base from this tree" >&2 && exit 1)

# Add debugging tools
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    gdb \
    strace \
    curl \
    && rm -rf /var/lib/apt/lists/*

RUN pip3 install --no-cache-dir py-spy

# Copy Go binaries
COPY --from=go-builder /bin/nvsnap-agent /criu-bundle/nvsnap-agent
COPY --from=go-builder /bin/nvsnap-mount-prep /criu-bundle/nvsnap-mount-prep
COPY --from=go-builder /bin/nvsnap-rootfs-restore /criu-bundle/nvsnap-rootfs-restore
# Runs the steps the webhook adds to pods, from the node bundle (cmd/nvsnap-helper).
COPY --from=go-builder /bin/nvsnap-helper /criu-bundle/nvsnap-helper
# The node bundle version this image stages (docs/design/
# VERSIONED-NODE-BUNDLE.md): its tag, the same for every architecture, so
# a pod admitted by any node's agent mounts a version its own node stages.
ARG APP_VERSION=dev
RUN echo "${APP_VERSION}" > /criu-bundle/BUNDLE_VERSION
# Keeps restore placeholders and staging pods alive, from the node bundle.
COPY --from=idle-builder /bin/nvsnap-idle /criu-bundle/nvsnap-idle

# Third-party notices for the binaries above.
COPY NOTICE /usr/share/doc/nvsnap/NOTICE

# Bundle staging script: the agent DaemonSet's nvsnap-bundle-stage init
# container runs it to copy /criu-bundle/. onto a node hostPath that the
# rootfs L2 restore mounts as /nvsnap (nvsnap-rootfs-restore).
COPY scripts/restore-bundle-init.sh /criu-bundle/restore-bundle-init.sh
RUN chmod +x /criu-bundle/restore-bundle-init.sh

# cuda-checkpoint wrapper: resolves the host driver library path and strips
# any preload from the environment before exec'ing the real binary. Paths are
# relative to the nvsnap root, so the image also builds with that directory as
# the context and no staging step.
COPY docker/agent/cuda-checkpoint-wrapper.sh /criu-bundle/cuda-checkpoint
RUN chmod +x /criu-bundle/cuda-checkpoint
# Inside a workload, where the webhook mounts this bundle read-only at
# /criu-bundle, CRIU's CUDA plugin runs cuda-checkpoint from PATH, and the
# workload's driver libraries are already in its loader path: in-container/,
# first on that PATH, holds the real binary without the wrapper
# (internal/agent/bundle_tools.go, bundlePATH).
RUN mkdir -p /criu-bundle/in-container && \
    ln -s ../cuda-checkpoint.real /criu-bundle/in-container/cuda-checkpoint

# Create symlinks
RUN ln -sf /criu-bundle/nvsnap-agent /usr/local/bin/nvsnap-agent && \
    ln -sf /criu-bundle/criu /usr/local/sbin/criu && \
    ln -sf /criu-bundle/nvsnap-mount-prep /nvsnap-mount-prep

# Verify everything works
RUN echo "=== Agent ===" && /criu-bundle/nvsnap-agent --help 2>&1 | head -3 || true && \
    echo "=== Bundle contents ===" && ls -la /criu-bundle/

# Set ENTRYPOINT (not CMD) so K8s args append properly
ENTRYPOINT ["/criu-bundle/nvsnap-agent"]
