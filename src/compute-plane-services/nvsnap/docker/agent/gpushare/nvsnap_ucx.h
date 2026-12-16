/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * UCX's RDMA state, released and made again (nvsnap_ucx.c), as gpushare's
 * control verbs drive it. */
#ifndef NVSNAP_UCX_H
#define NVSNAP_UCX_H
#include <stddef.h>
#include <stdio.h>

#define NVSNAP_UCX_HIDDEN __attribute__((visibility("hidden")))

/* UCX contexts the app holds (made through this library). */
NVSNAP_UCX_HIDDEN int nvsnap_ucx_in_use(void);
/* 1 from a release until its rebuild. */
NVSNAP_UCX_HIDDEN int nvsnap_ucx_released(void);
/* Rebuilds so far: handles from before the first are mapped from then on. */
NVSNAP_UCX_HIDDEN unsigned nvsnap_ucx_generation(void);
/* "quiesce": refuse what cannot be released (fails closed, nothing
 * touched), hold new UCX work and drain within ms. 0 (held, or nothing to
 * do) or -1 with "err ..." and UCX running on. */
NVSNAP_UCX_HIDDEN int nvsnap_ucx_quiesce(char *reply, size_t n, int ms);
/* Let held UCX work run when no release followed (or no rebind will). */
NVSNAP_UCX_HIDDEN void nvsnap_ucx_open(void);
/* Launches held again ("hold", or a quiesce refused under it): UCX work a
 * quiesce held runs again, unless "release" took UCX down or a rebuild
 * holds it until its remap. */
NVSNAP_UCX_HIDDEN void nvsnap_ucx_unquiesce(void);
/* "release": destroy every UCX object. 0 with "ok ..." (or nothing to do,
 * reply untouched), -1 with "err ..." before anything was destroyed, or
 * -2 with "err ..." when UCX was left half released (broken for good: the
 * process must be replaced). */
NVSNAP_UCX_HIDDEN int nvsnap_ucx_release(char *reply, size_t n);
/* Make UCX again after a release: 0 or -1, as above. On -1 new UCX work
 * keeps waiting. hold: new UCX work waits on until nvsnap_ucx_open
 * (after "remap" installed peers' maps, or "resume"). Without a release,
 * no hold lets held work run. */
NVSNAP_UCX_HIDDEN int nvsnap_ucx_rebuild(char *reply, size_t n, int hold);
/* "fabmap": write this process's old -> new worker addresses and rkeys,
 * one "ucxa:"/"ucxr:" line each. Returns how many. */
NVSNAP_UCX_HIDDEN int nvsnap_ucx_map(FILE *f);
/* "remap": install one exchange line if it is UCX's (1; -1 malformed; 0
 * not UCX's). A stale address passed to ucp_ep_create, or rkey to
 * ucp_ep_rkey_unpack, is then replaced by the peer's current one. */
/* Before an exchange's lines: forget the rows of any earlier one. */
NVSNAP_UCX_HIDDEN void nvsnap_ucx_rebind_begin(void);
NVSNAP_UCX_HIDDEN int nvsnap_ucx_rebind_line(const char *line);
/* remap: the exchange read whole and parsed; its staged rows become the
 * peers' table (before that no reader sees any of them). */
NVSNAP_UCX_HIDDEN void nvsnap_ucx_rebind_commit(void);
/* After peers' maps are in: make dead endpoints again to their peers' new
 * addresses, and their rkeys, under the values the app holds. -1 with
 * "err ..." when one whose peer sent a map cannot be made again. */
NVSNAP_UCX_HIDDEN int nvsnap_ucx_revive(char *reply, size_t n);
#endif
