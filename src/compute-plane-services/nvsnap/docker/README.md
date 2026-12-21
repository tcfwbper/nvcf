<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# docker/

Dockerfiles for the nvsnap images. [`ci/build-image.sh`](../ci/build-image.sh)
builds them by component (`base`, `agent`, `server`, `l2-wait`; its
`blobstore` component names `docker/nvsnap-blobstore/Dockerfile`, which does
not exist), and
[`scripts/build-agent.sh`](../scripts/build-agent.sh) builds the agent's base
and app images; tags come from [`scripts/versions.sh`](../scripts/versions.sh).

## Image map

| Dockerfile | Image | Built by |
|---|---|---|
| [`agent/Dockerfile`](agent/Dockerfile), `--target base` | `nvsnap-agent-base`: CRIU (the fork and commit `scripts/versions.sh` pins), the gpushare libraries, the `cuda-checkpoint` CLI | `build-image.sh base`, `build-agent.sh base` |
| [`agent/Dockerfile`](agent/Dockerfile), final stage | `nvsnap-agent`: the Go binaries on that base | `build-image.sh agent`, `build-agent.sh app`, `make docker-build` |
| [`Dockerfile.server`](Dockerfile.server) | `nvsnap-server` with the web UI and demo workloads | `build-image.sh server`, `scripts/build-nvsnap-images.sh` |
| [`nvsnap-l2-wait/Dockerfile`](nvsnap-l2-wait/Dockerfile) | `nvsnap-l2-wait` ([`cmd/nvsnap-l2-wait`](../cmd/nvsnap-l2-wait/)) | `build-image.sh l2-wait` |

`agent/Dockerfile` is the only agent Dockerfile. A default build builds the
base and the app from one commit, as the release pipeline does;
`--build-arg BASE_IMAGE=<base>` reuses a base for local iteration, and the
base must carry `/criu-bundle/BASE_BUILD_INFO`.
`scripts/check-agent-dockerfile.sh` keeps it the only one, with its CRIU pin
equal to `versions.sh`.

Separately, [`BUILD.bazel`](../BUILD.bazel) defines two Bazel images with no
Dockerfile, `nvsnap_agent_image` and `nvsnap_server_image`: the Go binary
alone on distroless/static, so the agent has no CRIU or gpushare and the
server no UI (the comments beside them). No workflow pushes them.

## Stale or unreferenced

- `Dockerfile.agent`: copies `docker/phase2/criu-src/` and builds
  `cmd/restore-entrypoint`, neither of which exists; nothing builds it.
- `phase2/`: built by `scripts/build-container.sh`, which nothing calls and
  which copies a `bin/restore-entrypoint` whose source no longer exists.
- `criu-builder/`: nothing references its two Dockerfiles.
- `ci/build-image.sh blobstore` builds `docker/nvsnap-blobstore/Dockerfile`,
  which does not exist.

## Rules

- Every Docker-built image has a checked-in Dockerfile; never build from an
  ad-hoc inline Dockerfile.
- Bump the image tag in `versions.sh` on every rebuild; nodes cache by tag.

See [docs/design/THIRD-PARTY-FORKS.md](../docs/design/THIRD-PARTY-FORKS.md)
for the CRIU fork the base image builds.
