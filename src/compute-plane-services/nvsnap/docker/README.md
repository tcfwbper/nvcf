<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->
# docker/

Dockerfiles for every shipped image. Built by [`ci/build-image.sh`](../ci/build-image.sh)
(and `scripts/build-agent.sh` for the agent), tagged from
[`scripts/versions.sh`](../scripts/versions.sh).

## Image map

**Agent**

- [`agent/Dockerfile`](agent/Dockerfile): the whole agent image from this tree.
  Its base stages build CRIU (the fork and commit `scripts/versions.sh` pins),
  the gpushare libraries and the cuda-checkpoint CLI; its final stage adds the
  Go binaries. A default build builds both from one commit, as the release
  pipeline does; `--target base` builds the base alone, and
  `--build-arg BASE_IMAGE=<base>` reuses one for local iteration (the base must
  carry `/criu-bundle/BASE_BUILD_INFO`). `scripts/check-agent-dockerfile.sh`
  keeps it the only agent Dockerfile, its CRIU pin equal to `versions.sh`.

**Services**

- [`Dockerfile.server`](Dockerfile.server), [`nvsnap-l2-wait/`](nvsnap-l2-wait/).

**CRIU fork build** (see
[docs/design/THIRD-PARTY-FORKS.md](../docs/design/THIRD-PARTY-FORKS.md))

- [`criu-builder/`](criu-builder/).

## Rules

- Every image has a checked-in Dockerfile; never build from an ad-hoc inline
  Dockerfile.
- Bump the image tag in `versions.sh` on every rebuild; nodes cache by tag.
