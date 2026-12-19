<!--
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
-->

# tests/gpushare/host

Python tests of the gpushare libraries and `nvsnap-gpu-suspend` that need
no GPU: each compiles what it tests (or a probe program around it) against
the CUDA driver header and checks one behaviour, for example launch gating,
control-socket timeouts, the verbs library or NIXL pause and resume.

## Used by

- The `nvsnap gpushare` GitHub workflow, on its `linux/amd64` job, installs
  `libibverbs-dev` (for `test_ibv.py`, `test_net_plugin.py` and `test_rdma_fd_reuse.py`), runs every `test_*.py` here with
  `CUDA_INC` pointing at a `cuda.h`, and fails a run in which a test
  reports itself skipped.
- By hand, from `src/compute-plane-services/nvsnap`:
  `python3 -I tests/gpushare/host/<test>.py` (each file's docstring shows
  how). A test that lacks gcc, `cuda.h` or (for `test_ibv.py`,
  `test_net_plugin.py` and `test_rdma_fd_reuse.py`) the verbs headers skips
  and still exits 0. `test_timens_start.py` needs root to make a time
  namespace with offsets: it re-runs itself with `sudo -n` (passwordless on
  the GitHub runner) and skips without it.

## Key files

Each `test_*.py` runs on its own; its docstring states the behaviour it
checks. `test_fd_identity.py`, `test_ibv.py`, `test_ibverbs_dlopen.py`,
`test_import_keeper.py`, `test_memory_guard.py`, `test_net_plugin.py`, `test_nixl_host.py`,
`test_rdma_fd_reuse.py`, `test_rdma_nccl.py`, `test_result_line.py`, `test_timens_start.py`, `test_ucx_fds.py` and
`test_ucx_routes.py` import helpers from sibling tests in this directory, so they do not run
if copied out alone.
`test_result_line.py` checks the tool's result line and exit status for
every outcome
([GPUSHARE.md, "Result line"](../../../docs/design/GPUSHARE.md#result-line)).
