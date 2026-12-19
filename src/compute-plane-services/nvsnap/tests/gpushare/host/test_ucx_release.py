#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""UCX's RDMA state is released at "quiesce" and made again after it, under
any engine (nvsnap_ucx.c).

No GPU and no UCX. A stub libucp, built against UCX's own headers:
  * opens an "RDMA device" file per context (in a directory the library is
    told is /dev/infiniband) and closes it at cleanup;
  * hands out objects from a free list, so a new object reuses the address
    of a destroyed one, as UCX's allocator does;
  * counts a call on a destroyed object as a use after free.
A plugin linked against it is dlopen'ed RTLD_LOCAL by a worker with the
library preloaded, as NIXL loads its UCX plugin, and the test talks to the
worker's control socket. It checks that

  * "quiesce" holds UCX work and passes (with UCX contexts held, the RDMA
    count refuses nothing: UCX's files cannot be told from others'); a
    "resume" then leaves UCX as it was;
  * "release" destroys every UCX object, closing the RDMA file;
  * "release"'s last step, the fence, finds every RDMA file and mapping
    left in procfs, for a UCX-only rank and an NCCL+UCX one: an RDMA file
    another thread opened during UCX's init, a mapping left after its file
    closed (before "quiesce" or after it), and a file opened between
    "quiesce" and "release" each refuse the release, untouched, and a rank
    without NCCL runs on after the rollback; regular files opened at those
    times refuse nothing. Every "ok" release is checked against procfs;
  * an mx pause with UCX contexts held passes with the app's RDMA file
    beside UCX's (they cannot be told apart), and the fence then refuses
    that file; with no UCX context held, the pause refuses it;
  * "load" makes the context, worker, active-message handler and memory
    registration again, and UCX work runs at "remap" or "resume"; the
    event fd number the app polls stays valid and is the new worker's;
  * endpoints and rkeys from before are dead: a put on one fails with
    UCS_ERR_CONNECTION_RESET, closing it (ucp_ep_close_nbx or the older
    ucp_ep_close_nb) succeeds, and no call reaches a destroyed object;
  * a new endpoint whose address UCX reuses gets a stand-in value, and
    works;
  * after "fabmap" and "remap" with the map, an endpoint made to a peer's
    address, and its rkey, work again under the app's values (an endpoint
    made without an address stays dead); without the map it stays dead;
  * after "fabmap" and "remap" with the map, an endpoint and rkey
    made from the address and rkey cached before the release (as NIXL
    caches its agent metadata) reach the new worker and memory; without
    the rebind they are refused as stale;
  * the rebuild's memory registration, which calls CUDA functions gpushare
    wraps (as UCX's memory detection does), completes: it does not wait on
    gpushare's state lock, which the rebuild holds;
  * a quiesce refused after it held UCX work (NCCL's fence busy) lets UCX
    work run again as found, or keeps it held for its remap;
  * a request the app has not freed refuses "quiesce" as busy, with nothing
    destroyed;
  * memory mapped with ALLOCATE, or a ucp_* import the library does not
    handle, refuses "quiesce" with the reason, with nothing destroyed.
  * the import check looks only at objects that can hold a handle: a
    library importing calls the library does not handle (as HPC-X's
    libopen-pal does) that made no context and was given no handle does not
    refuse, and NIXL's context is released and rebuilt beside it; the same
    library refuses, by name, once it made a context, once it calls UCX
    with a worker the plugin made, or when it is in the plugin's needed
    closure (two links down).
  * memory a completion callback maps with ALLOCATE during the drain
    refuses "quiesce" too (the checks run again after the drain), and
    "release" then destroys nothing;
  * a worker another thread destroys while the drain looks workers up is
    not progressed after it is freed;
  * a completion callback that the release's forced close of an endpoint
    runs may call UCX (close that endpoint) without hanging the release,
    and cannot make new UCX objects then;
  * ucp_request_cancel waits for the gate as other calls do; across a
    release it does nothing (the request went with its worker);
  * ucp_request_check_status and ucp_request_free, which must not wait
    (the drain needs the app to free requests), do not reach UCX while
    released: cancelled, and nothing;
  * every ucp_/uct_/ucs_ call the library exports enters the gate, or is
    listed with why no release can touch what it takes (a guard);
  * an app's epoll set on a worker's event fd wakes after a rebuild also
    when it was added by the raw epoll_ctl system call (as Go's runtime
    adds it), before the release or while released;
  * the importer refuses also when its UCX call is a tail call (the return
    address is its caller's, in the worker program), and a tail call inside
    the plugin's own code names the plugin alone (the importer beside it
    does not refuse);
  * the app's own dups of a worker's event fd are never written over: a
    dup refuses "release" (ucx-efd-aliases) with nothing destroyed, one
    made while released fails the rebuild, and the app's numbers are the
    same open files through release, rollback and rebuild (checked from
    outside the worker, also inside UCX's worker destroy);
  * a 320-byte packed rkey (UCX packs a key per memory domain) is unpacked
    again at the remap, and a put and a get on it work;
  * a context made as NIXL 1.4.0's UCX backend makes it (a config read and
    changed key by key) and one made as Open MPI 5's pml/ucx makes it (with
    node_local_id, which UCX headers before 1.22 lack) are released and
    made again with the same parameters and config, and a put and a get
    work after;
  * a context with a field_mask bit the library does not know, or given a
    config it did not see read, refuses "quiesce" naming the bits or the
    config and the file that made it, with nothing destroyed.

Run: python3 -I tests/gpushare/host/test_ucx_release.py
(CUDA_INC names the directory with cuda.h, default /usr/local/cuda/include;
UCX's headers come from the compiler's path: CPATH, or /usr/include.)
"""

import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import ctypes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_rdma_nccl import CUDA_INC, SHIM, SRC, STUB  # noqa: E402

# The fake verbs library's fence and connect, as test_rdma_nccl.py writes them.
FENCE_HEAD = "int nvsnap_ibv_fence(char *r, size_t n)\n{"
CONNECT_OK = 'int nvsnap_ibv_connect(const char *p, char *r, size_t n) { (void)p; snprintf(r, n, "ok"); return 0; }'

# Where the worker's thread waits at the gate: the futex system call
# (/proc/<pid>/syscall), not the read of its next command.
FUTEX = {"x86_64": 202, "aarch64": 98}.get(os.uname().machine)


def blocked_in_futex(pid):
    with open("/proc/%d/syscall" % pid) as f:
        return f.read().split()[0] == str(FUTEX)

UCP = r"""
#include <cuda.h>
#include <fcntl.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>
#include <stdint.h>
#include <sys/eventfd.h>
#include <unistd.h>
#include <ucp/api/ucp.h>

/* INIT_FOREIGN=<path>: each ucp_init, while UCX opens its device, another
 * thread of the app opens <path> (and keeps it): a file opened "during"
 * UCX's init that is not UCX's. */
static void *open_foreign(void *p) { return (void *)(intptr_t)open((const char *)p, O_RDONLY | O_CLOEXEC); }

enum { LIVE = 0x11ce, DEAD = 0xdead };
struct o { int magic, kind, fd; unsigned serial; ucp_am_recv_callback_t am; void *am_arg; struct o *next; };
static struct o *freelist;
static unsigned serials;
/* A worker's address and a memh's packed rkey name the object and its
 * serial: one from a destroyed object is refused, even when a new object
 * reuses its memory. */
struct stamp { void *o; unsigned serial; char what[4]; };
static int stamp_live(const void *p, int kind)
{
    const struct stamp *s = p;
    const struct o *o = s->o;
    return o && o->magic == LIVE && o->kind == kind && o->serial == s->serial;
}
static void *stamp(void *p)
{
    struct stamp *s = malloc(sizeof(*s));
    *s = (struct stamp){ p, ((struct o *)p)->serial, "STM" };
    return s;
}
int stub_live[8];   /* by kind: 1 ctx 2 worker 3 ep 4 memh 5 rkey 6 request */
int stub_uaf;       /* calls on a destroyed object */
int stub_efd = -1;  /* the live worker's event fd */
int stub_fail_ep_create;  /* the next n ucp_ep_create calls fail (UCS_ERR_UNREACHABLE) */
int stub_signals;  /* ucp_worker_signal calls that reached UCX */
int stub_fail_mem_map;  /* the next n ucp_mem_map calls fail (UCS_ERR_NO_MEMORY) */
int stub_fail_rkey_pack;  /* the next n ucp_rkey_pack calls fail (UCS_ERR_NO_MEMORY) */
/* UCX's GPU-device memory lists (ucs_status_t is a one-byte enum). */
int stub_dev_creates;  /* creates that reached UCX */
int8_t ucp_device_local_mem_list_create(const void *params, void **h) { (void)params; stub_dev_creates++; *h = malloc(1); return 0; }
void ucp_device_mem_list_release(void *h) { free(h); }
int stub_huge_address;  /* ucp_worker_query reports an address no malloc can hold */
int stub_cancels;  /* ucp_request_cancel calls that reached UCX on a live worker */

static struct o *mk(int kind)
{
    struct o *o = freelist;
    if (o) freelist = o->next;
    else o = malloc(sizeof(*o));
    memset(o, 0, sizeof(*o));
    o->magic = LIVE;
    o->kind = kind;
    o->serial = ++serials;
    o->fd = -1;
    stub_live[kind]++;
    return o;
}
static int ok(void *p, int kind)
{
    struct o *o = p;
    if (!o || o->magic != LIVE || o->kind != kind) { stub_uaf++; return 0; }
    return 1;
}
int stub_ok(void *p, int kind) { return ok(p, kind); }  /* for calls in a file of their own */
static void rm(void *p)
{
    struct o *o = p;
    stub_live[o->kind]--;
    o->magic = DEAD;
    o->next = freelist;
    freelist = o;
}

/* A config is what it was read with and each change made to it, in order. */
struct cfg { char log[512]; };
ucs_status_t ucp_config_read(const char *e, const char *f, ucp_config_t **c)
{
    struct cfg *g = calloc(1, sizeof(*g));
    snprintf(g->log, sizeof(g->log), "read(%s,%s)", e ? e : "-", f ? f : "-");
    *c = (ucp_config_t *)g;
    return UCS_OK;
}
ucs_status_t ucp_config_modify(ucp_config_t *c, const char *n, const char *v)
{
    struct cfg *g = (struct cfg *)c;
    size_t l = strlen(g->log);
    snprintf(g->log + l, sizeof(g->log) - l, " %s=%s", n, v);
    return UCS_OK;
}
void ucp_config_release(ucp_config_t *c) { free(c); }
/* What the latest ucp_init was given, as UCX reads it: each field its
 * field_mask names (node_local_id where UCX 1.22's ucp_params_t has it,
 * after name, whatever the headers here have), and the config's log. */
char stub_init[1024];
int stub_inits;
ucs_status_t ucp_init_version(unsigned a, unsigned b, const ucp_params_t *p, const ucp_config_t *c, ucp_context_h *x)
{
    uint64_t fm = p->field_mask;
    size_t nlid = 0;
    char *s = stub_init;
    size_t m = sizeof(stub_init);
    int k;
    if (fm & (1ULL << 9)) memcpy(&nlid, (const char *)p + offsetof(ucp_params_t, name) + sizeof(const char *), sizeof(nlid));
    k = snprintf(s, m, "api=%u.%u fm=%#llx", a, b, (unsigned long long)fm); s += k; m -= k;
    if (fm & UCP_PARAM_FIELD_FEATURES) { k = snprintf(s, m, " features=%#llx", (unsigned long long)p->features); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_REQUEST_SIZE) { k = snprintf(s, m, " request_size=%zu", p->request_size); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_REQUEST_INIT) { k = snprintf(s, m, " request_init=%p", (void *)p->request_init); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_REQUEST_CLEANUP) { k = snprintf(s, m, " request_cleanup=%p", (void *)p->request_cleanup); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_TAG_SENDER_MASK) { k = snprintf(s, m, " tag_sender_mask=%#llx", (unsigned long long)p->tag_sender_mask); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_MT_WORKERS_SHARED) { k = snprintf(s, m, " mt_workers_shared=%d", p->mt_workers_shared); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_ESTIMATED_NUM_EPS) { k = snprintf(s, m, " estimated_num_eps=%zu", p->estimated_num_eps); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_ESTIMATED_NUM_PPN) { k = snprintf(s, m, " estimated_num_ppn=%zu", p->estimated_num_ppn); s += k; m -= k; }
    if (fm & UCP_PARAM_FIELD_NAME) { k = snprintf(s, m, " name=%s", p->name ? p->name : "(null)"); s += k; m -= k; }
    if (fm & (1ULL << 9)) { k = snprintf(s, m, " node_local_id=%zu", nlid); s += k; m -= k; }
    snprintf(s, m, " config=[%s]", c ? ((const struct cfg *)c)->log : "none");
    stub_inits++;
    struct o *o = mk(1);
    o->fd = open(getenv("STUB_IBDEV"), O_RDONLY | O_CLOEXEC);
    pthread_t t;
    void *ffd = (void *)(intptr_t)-1;
    if (getenv("INIT_FOREIGN") &&
        (pthread_create(&t, NULL, open_foreign, getenv("INIT_FOREIGN")) || pthread_join(t, &ffd) || (intptr_t)ffd < 0))
        abort();
    *x = (ucp_context_h)o;
    return o->fd < 0 ? UCS_ERR_IO_ERROR : UCS_OK;
}
void ucp_cleanup(ucp_context_h x) { if (ok(x, 1)) { close(((struct o *)x)->fd); rm(x); } }
ucs_status_t ucp_context_query(ucp_context_h x, ucp_context_attr_t *a) { (void)a; return ok(x, 1) ? UCS_OK : UCS_ERR_INVALID_PARAM; }
ucs_status_t ucp_worker_create(ucp_context_h x, const ucp_worker_params_t *p, ucp_worker_h *w)
{
    (void)p;
    if (!ok(x, 1)) return UCS_ERR_INVALID_PARAM;
    struct o *o = mk(2);
    o->fd = stub_efd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    *w = (ucp_worker_h)o;
    return UCS_OK;
}
/* DESTROY_HOOK=<dir>: each destroy, once UCX's close of its event fd has
 * returned, says so on <dir>/at and waits for a byte on <dir>/go (FIFOs):
 * the test looks at the app's numbers at that moment. */
static void destroy_hook(void)
{
    const char *d = getenv("DESTROY_HOOK");
    char p[512], c = 'x';
    if (!d) return;
    snprintf(p, sizeof(p), "%s/at", d);
    int fd = open(p, O_WRONLY | O_CLOEXEC);
    if (fd < 0 || write(fd, &c, 1) != 1) abort();
    close(fd);
    snprintf(p, sizeof(p), "%s/go", d);
    if ((fd = open(p, O_RDONLY | O_CLOEXEC)) < 0 || read(fd, &c, 1) != 1) abort();
    close(fd);
}
void ucp_worker_destroy(ucp_worker_h w)
{
    if (ok(w, 2)) { close(((struct o *)w)->fd); destroy_hook(); stub_efd = -1; rm(w); }
}
ucs_status_t ucp_worker_query(ucp_worker_h w, ucp_worker_attr_t *a)
{
    if (!ok(w, 2)) return UCS_ERR_INVALID_PARAM;
    if (a->field_mask & UCP_WORKER_ATTR_FIELD_ADDRESS)
        a->address = (ucp_address_t *)stamp(w),
        a->address_length = stub_huge_address ? (size_t)1 << 62 : sizeof(struct stamp);
    return UCS_OK;
}
/* A request with a send callback completes at the next progress, which
 * calls the callback (as UCX does, from inside ucp_worker_progress). */
static void *pend_req, *pend_data;
static ucp_send_nbx_callback_t pend_cb;
/* A forced close with a send still pending on the endpoint: the close is in
 * progress until the next progress, which completes the send as cancelled
 * (its callback runs from inside that progress, as UCX's does). */
static void *close_req;
unsigned ucp_worker_progress(ucp_worker_h w)
{
    ok(w, 2);
    if (close_req) {
        void *r = pend_req;
        close_req = NULL;
        pend_req = NULL;
        if (r) pend_cb(r, UCS_ERR_CANCELED, pend_data);
        return 1;
    }
    void *r = pend_req;
    if (!r) return 0;
    pend_req = NULL;
    pend_cb(r, UCS_OK, pend_data);
    return 1;
}
ucs_status_t ucp_worker_get_efd(ucp_worker_h w, int *fd) { if (!ok(w, 2)) return UCS_ERR_INVALID_PARAM; *fd = ((struct o *)w)->fd; return UCS_OK; }
ucs_status_t ucp_worker_arm(ucp_worker_h w) { return ok(w, 2) ? UCS_OK : UCS_ERR_INVALID_PARAM; }
/* As UCX's: the worker's event fd becomes readable. */
ucs_status_t ucp_worker_signal(ucp_worker_h w)
{
    if (!ok(w, 2)) return UCS_ERR_INVALID_PARAM;
    stub_signals++;
    uint64_t one = 1;
    return write(((struct o *)w)->fd, &one, sizeof(one)) == sizeof(one) ? UCS_OK : UCS_ERR_IO_ERROR;
}
void ucp_worker_release_address(ucp_worker_h w, ucp_address_t *a) { (void)w; free(a); }
ucs_status_t ucp_worker_set_am_recv_handler(ucp_worker_h w, const ucp_am_handler_param_t *p)
{
    if (!ok(w, 2)) return UCS_ERR_INVALID_PARAM;
    ((struct o *)w)->am = p->cb;
    ((struct o *)w)->am_arg = p->arg;
    return UCS_OK;
}
ucs_status_ptr_t ucp_worker_flush_nbx(ucp_worker_h w, const ucp_request_param_t *p) { (void)p; ok(w, 2); return NULL; }
int stub_ep_creates;  /* ucp_ep_create calls that reached UCX, failed ones included */
ucs_status_t ucp_ep_create(ucp_worker_h w, const ucp_ep_params_t *p, ucp_ep_h *e)
{
    stub_ep_creates++;
    if (!ok(w, 2)) return UCS_ERR_INVALID_PARAM;
    if (stub_fail_ep_create > 0) { stub_fail_ep_create--; return UCS_ERR_UNREACHABLE; }
    if ((p->field_mask & UCP_EP_PARAM_FIELD_REMOTE_ADDRESS) && !stamp_live(p->address, 2)) return UCS_ERR_UNREACHABLE;
    *e = (ucp_ep_h)mk(3);
    return UCS_OK;
}
ucs_status_ptr_t ucp_ep_close_nbx(ucp_ep_h e, const ucp_request_param_t *p)
{
    (void)p;
    if (!ok(e, 3)) return NULL;
    rm(e);
    if (pend_req) return close_req = mk(6);
    return NULL;
}
ucs_status_ptr_t ucp_ep_close_nb(ucp_ep_h e, unsigned m) { (void)m; if (ok(e, 3)) rm(e); return NULL; }
ucs_status_ptr_t ucp_ep_flush_nbx(ucp_ep_h e, const ucp_request_param_t *p) { (void)p; ok(e, 3); return NULL; }
ucs_status_t ucp_ep_evaluate_perf(ucp_ep_h e, const ucp_ep_evaluate_perf_param_t *p, ucp_ep_evaluate_perf_attr_t *a) { (void)p; (void)a; return ok(e, 3) ? UCS_OK : UCS_ERR_INVALID_PARAM; }
/* As UCX's memory detection does: a CUDA call that gpushare wraps, taking its
 * state lock. It reaches the stub driver, which lacks it: the result does not
 * matter. */
ucs_status_t ucp_mem_map(ucp_context_h x, const ucp_mem_map_params_t *p, ucp_mem_h *m)
{
    CUmemGenericAllocationHandle h;
    if (!ok(x, 1)) return UCS_ERR_INVALID_PARAM;
    if (stub_fail_mem_map > 0) { stub_fail_mem_map--; return UCS_ERR_NO_MEMORY; }
    cuMemRetainAllocationHandle(&h, p->address);
    *m = (ucp_mem_h)mk(4);
    return UCS_OK;
}
ucs_status_t ucp_mem_unmap(ucp_context_h x, ucp_mem_h m) { if (!ok(x, 1) || !ok(m, 4)) return UCS_ERR_INVALID_PARAM; rm(m); return UCS_OK; }
ucs_status_t ucp_mem_query(const ucp_mem_h m, ucp_mem_attr_t *a) { (void)a; return ok(m, 4) ? UCS_OK : UCS_ERR_INVALID_PARAM; }
/* A packed rkey is the stamp, then (stub_rkey_len set) bytes of the
 * object's own up to that length, as UCX packs a key per memory domain. */
int stub_rkey_len;
ucs_status_t ucp_rkey_pack(ucp_context_h x, ucp_mem_h m, void **b, size_t *n)
{
    if (!ok(x, 1) || !ok(m, 4)) return UCS_ERR_INVALID_PARAM;
    if (stub_fail_rkey_pack > 0) { stub_fail_rkey_pack--; return UCS_ERR_NO_MEMORY; }
    size_t len = stub_rkey_len > (int)sizeof(struct stamp) ? (size_t)stub_rkey_len : sizeof(struct stamp);
    unsigned char *p = malloc(len);
    void *s = stamp(m);
    memcpy(p, s, sizeof(struct stamp));
    free(s);
    for (size_t i = sizeof(struct stamp); i < len; i++) p[i] = (unsigned char)(((struct o *)m)->serial * 31 + i);
    *b = p;
    *n = len;
    return UCS_OK;
}
void ucp_rkey_buffer_release(void *b) { free(b); }
ucs_status_t ucp_ep_rkey_unpack(ucp_ep_h e, const void *b, ucp_rkey_h *k)
{
    if (!ok(e, 3)) return UCS_ERR_INVALID_PARAM;
    if (!stamp_live(b, 4)) return UCS_ERR_INVALID_PARAM;  /* a stale key */
    *k = (ucp_rkey_h)mk(5);
    return UCS_OK;
}
void ucp_rkey_destroy(ucp_rkey_h k) { if (ok(k, 5)) rm(k); }
/* A put with param->user_data set leaves a request for the app to free. */
static ucs_status_ptr_t op(ucp_ep_h e, ucp_rkey_h k, const ucp_request_param_t *p)
{
    if (!ok(e, 3) || (k && !ok(k, 5))) return UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM);
    if (p && (p->op_attr_mask & UCP_OP_ATTR_FIELD_MEMH) && !ok(p->memh, 4)) return UCS_STATUS_PTR(UCS_ERR_INVALID_PARAM);
    if (p && (p->op_attr_mask & UCP_OP_ATTR_FIELD_REQUEST) && (p->op_attr_mask & UCP_OP_ATTR_FIELD_CALLBACK)) {
        pend_req = p->request, pend_cb = p->cb.send, pend_data = NULL;  /* in the app's own request storage */
        return p->request;
    }
    if (p && (p->op_attr_mask & UCP_OP_ATTR_FIELD_USER_DATA)) {
        struct o *r = mk(6);
        if (p->op_attr_mask & UCP_OP_ATTR_FIELD_CALLBACK) pend_req = r, pend_cb = p->cb.send, pend_data = p->user_data;
        return r;
    }
    return NULL;
}
ucs_status_ptr_t ucp_put_nbx(ucp_ep_h e, const void *b, size_t n, uint64_t r, ucp_rkey_h k, const ucp_request_param_t *p) { (void)b; (void)n; (void)r; return op(e, k, p); }
ucs_status_ptr_t ucp_get_nbx(ucp_ep_h e, void *b, size_t n, uint64_t r, ucp_rkey_h k, const ucp_request_param_t *p) { (void)b; (void)n; (void)r; return op(e, k, p); }
ucs_status_ptr_t ucp_am_send_nbx(ucp_ep_h e, unsigned id, const void *h, size_t hl, const void *b, size_t n, const ucp_request_param_t *p) { (void)id; (void)h; (void)hl; (void)b; (void)n; return op(e, NULL, p); }
ucs_status_t ucp_request_check_status(void *r) { return !ok(r, 6) ? UCS_ERR_INVALID_PARAM : r == close_req ? UCS_INPROGRESS : UCS_OK; }
void ucp_request_free(void *r) { if (ok(r, 6)) rm(r); }
void ucp_request_cancel(ucp_worker_h w, void *r) { (void)r; if (ok(w, 2)) stub_cancels++; }
/* Not handled by the library: a plugin importing it refuses the release. */
ucs_status_ptr_t ucp_tag_send_nbx(ucp_ep_h e, const void *b, size_t n, ucp_tag_t t, const ucp_request_param_t *p) { (void)b; (void)n; (void)t; return op(e, NULL, p); }
"""

# The driver call the stub UCX makes (see ucp_mem_map). It succeeds, so gpushare records the handle under its lock.
CUDA_RETAIN = r"""
int cuMemRetainAllocationHandle(unsigned long long *h, void *a) { (void)a; *h = 0x5eed; return 0; /* CUDA_SUCCESS: gpushare records it, under its lock */ }
"""

# The plugin: what NIXL's UCX plugin does with UCX, by command.
PLUGIN = r"""
#include <dlfcn.h>
#include <pthread.h>
#include <stddef.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/filter.h>
#include <linux/kcmp.h>
#include <linux/seccomp.h>
#include <sys/epoll.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <dirent.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <ucp/api/ucp.h>
static ucp_context_h ctx;
static int epfd = -1;  /* the app's own epoll set, with the worker's event fd in it */
static ucp_worker_h w;
static ucp_mem_h memh;
static ucp_ep_h ep, ep2;
static ucp_rkey_h rkey, rkey2;
static void *held_req;
static int efd = -1;
static ucp_worker_h untracked_w;  /* '[' */
static int untracked_efd = -1;
static char buf[4096];
static int dupfd = -1;  /* the app's dup of the worker's event fd */
static int epfd2 = -1;  /* ';': the app's second number for its epoll set */
static ucp_worker_h extra[8];
static int n_extra, extra_efd[8];
static char cached_addr[64], cached_rkey[1024];  /* as NIXL keeps them in its agent metadata */

/* A seccomp filter on every thread of the process (as a container runtime's
 * profile without kcmp): kcmp fails with EPERM; only for KCMP_EPOLL_TFD
 * when epoll_only. */
static int deny_kcmp(int epoll_only)
{
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_kcmp, 0, 3),
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[2])),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, KCMP_EPOLL_TFD, 0, (unsigned char)(epoll_only ? 1 : 0)),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog p = { sizeof(f) / sizeof(f[0]), f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return -1;
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &p);
}
static ucs_status_t am(void *a, const void *h, size_t hl, void *d, size_t l, const ucp_am_recv_param_t *p)
{ (void)a; (void)h; (void)hl; (void)d; (void)l; (void)p; return UCS_OK; }

static int put(ucp_ep_h e, ucp_rkey_h k, int keep)
{
    ucp_request_param_t p = { .op_attr_mask = UCP_OP_ATTR_FIELD_MEMH, .memh = memh };
    if (keep) p.op_attr_mask |= UCP_OP_ATTR_FIELD_USER_DATA;
    ucs_status_ptr_t r = ucp_put_nbx(e, buf, 8, 0, k, &p);
    if (UCS_PTR_IS_ERR(r)) return UCS_PTR_STATUS(r);
    if (r && keep) held_req = r;
    else if (r) ucp_request_free(r);
    return 0;
}

/* As an engine's completion callback does: send the next message, from
 * inside the progress that completed this one, and free the request. */
static int cb_puts, cb_put_status = -1;
static void resend(void *req, ucs_status_t st, void *data)
{
    (void)st; (void)data;
    ucp_request_param_t p = { .op_attr_mask = UCP_OP_ATTR_FIELD_MEMH, .memh = memh };
    ucs_status_ptr_t r = ucp_put_nbx(ep, buf, 8, 0, rkey, &p);
    cb_put_status = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0;
    if (UCS_PTR_IS_PTR(r)) ucp_request_free(r);
    cb_puts++;
    ucp_request_free(req);
}

/* As a completion callback may do: map memory UCX allocates (4 KiB). */
static int cb_map_status = -1;
static ucp_mem_h cb_memh;
static void map_from_cb(void *req, ucs_status_t st, void *data)
{
    (void)st; (void)data;
    ucp_mem_map_params_t mp = { .field_mask = UCP_MEM_MAP_PARAM_FIELD_LENGTH | UCP_MEM_MAP_PARAM_FIELD_FLAGS,
                                .length = 4096, .flags = UCP_MEM_MAP_ALLOCATE };
    cb_map_status = ucp_mem_map(ctx, &mp, &cb_memh);
    ucp_request_free(req);
}

/* A send in the app's own request storage whose callback, run when the
 * release's forced close cancels it, takes the engine's error path: close
 * the endpoint, and (as a careless one might) map new memory. */
static char app_req[256];
static int cbx_runs, cbx_status = 1, cbx_close = 1, cbx_map = 1;
static int cbx_recycle, recycle_w = -1, cbx_newdup, cbx_swap_efd;  /* 'J': the callback also puts a pipe of its own at the dup's number */
static void close_on_cancel(void *req, ucs_status_t st, void *data)
{
    (void)req; (void)data;
    cbx_runs++;
    int p[2];
    if (cbx_newdup) {  /* a new dup of the event fd, watched by a new epoll set */
        struct epoll_event ev = { .events = EPOLLIN, .data.u64 = 7 };
        if (epfd >= 0) close(epfd);
        epfd = epoll_create1(EPOLL_CLOEXEC);
        dupfd = dup(efd);
        epoll_ctl(epfd, EPOLL_CTL_ADD, dupfd, &ev);
    }
    if (cbx_swap_efd && !pipe(p)) {  /* the app's own number of the event fd becomes a pipe of its own */
        close(efd);
        if (dup2(p[0], efd) == efd) close(p[0]);
        close(p[1]);
    }
    if (cbx_recycle && !pipe(p)) {
        close(dupfd);
        if (dup2(p[0], dupfd) == dupfd) close(p[0]);
        recycle_w = p[1];
    }
    cbx_status = st;
    ucs_status_ptr_t r = ucp_ep_close_nbx(ep, NULL);
    cbx_close = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0;
    ucp_mem_map_params_t mp = { .field_mask = UCP_MEM_MAP_PARAM_FIELD_LENGTH | UCP_MEM_MAP_PARAM_FIELD_FLAGS,
                                .length = 4096, .flags = UCP_MEM_MAP_ALLOCATE };
    ucp_mem_h m;
    cbx_map = ucp_mem_map(ctx, &mp, &m);
}

/* A request cancel on its own thread (it may wait for the gate). */
static pthread_t cancel_th;
static int cancel_started;

/* A device-list create on its own thread (it waits at the launch gate). */
int8_t ucp_device_local_mem_list_create(const void *params, void **h);
static pthread_t dev_th;
static int dev_started, dev_status = 99;
/* '"': close_range(CLOSE_RANGE_UNSHARE) above every number: a copy of
 * the table, the worker's event fd included, then waits. */
static pthread_t private_th;
static int private_up;
static void *private_main(void *a)
{
    int r = (int)syscall(436 /* close_range */, 0x7fffffffU, ~0U, 2U /* CLOSE_RANGE_UNSHARE */);
    __atomic_store_n(&private_up, r ? -1 : 1, __ATOMIC_SEQ_CST);
    for (;;) pause();
    return a;
}

static void *dev_main(void *a)
{
    void *h = NULL;
    (void)a;
    __atomic_store_n(&dev_started, 1, __ATOMIC_SEQ_CST);
    dev_status = ucp_device_local_mem_list_create(NULL, &h);
    return NULL;
}
static void *cancel_main(void *a)
{
    (void)a;
    __atomic_store_n(&cancel_started, 1, __ATOMIC_SEQ_CST);
    ucp_request_cancel(w, app_req);
    return NULL;
}

/* For the race worker: destroy the worker (on its own thread), and does a
 * ucp call reach UCX now (the gate is open)? */
void race_destroy(void) { ucp_worker_destroy(w); w = NULL; }
int race_gate_open(void)
{
    extern int stub_signals;
    int before = stub_signals;
    ucp_worker_signal(w);
    return stub_signals != before;
}

/* As an engine's worker wrapper: optimized, it tail-calls UCX (from code
 * in this same object). */
__attribute__((noinline)) static unsigned progress_once(ucp_worker_h x) { return ucp_worker_progress(x); }

static int link_up(ucp_ep_h *e, ucp_rkey_h *k)
{
    ucp_ep_params_t ep_p = { .field_mask = 0 };
    void *rb; size_t rs;
    int s = ucp_ep_create(w, &ep_p, e);
    if (!s) s = ucp_rkey_pack(ctx, memh, &rb, &rs);
    if (!s) s = ucp_ep_rkey_unpack(*e, rb, k), ucp_rkey_buffer_release(rb);
    return s;
}

/* Make the context (and say how to make the worker) as each user does:
 *   'i', 'A': this test's own;
 *   '1': NIXL 1.4.0's UCX backend (nixlUcxContext, src/plugins/ucx/ucx_utils.cpp):
 *        features and mt_workers_shared, the config read from the environment
 *        and changed key by key (nixl::ucx::config), released after the init;
 *   '2': Open MPI 5's pml/ucx (mca_pml_ucx_open, ompi/mca/pml/ucx/pml_ucx.c,
 *        as HPC-X 2.51 builds it): every older field and node_local_id, a
 *        config read with the "MPI" prefix; the worker with FLAGS;
 *   '3': '2' with a field_mask bit no UCX here defines (1 << 10);
 *   '4': '1' with a config read from UCX directly, not through ucp_config_read
 *        as the library sees it. */
static char first_init[1024];  /* the stub's record of the first init */
static void req_init(void *r) { (void)r; }
static void req_cleanup(void *r) { (void)r; }
static int make_ctx(char c, ucp_worker_params_t *wp)
{
    extern char stub_init[];
    ucp_config_t *cfg;
    int s;
    /* ucp_params_t with room for node_local_id after name, as UCX 1.22 lays it out
     * (the headers here may not have the field). */
    struct { ucp_params_t p; size_t tail; } pp;
    memset(&pp, 0, sizeof(pp));
    wp->field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE;
    wp->thread_mode = UCS_THREAD_MODE_MULTI;
    if (c == '1' || c == '4') {
        if (c == '4') {
            void *u = dlopen("libucp-x.so", RTLD_NOW | RTLD_NOLOAD);
            ucs_status_t (*rd)(const char *, const char *, ucp_config_t **) =
                (ucs_status_t (*)(const char *, const char *, ucp_config_t **))dlsym(u, "ucp_config_read");
            s = rd(NULL, NULL, &cfg);
        } else {
            s = ucp_config_read(NULL, NULL, &cfg);
        }
        const char *mods[][2] = { { "RNDV_THRESH", "inf" }, { "MAX_RMA_RAILS", "2" }, { "IB_PCI_RELAXED_ORDERING", "try" },
                                  { "RC_GDA_NUM_CHANNELS", "0" }, { "MAX_HCA_PER_GPU", "auto" },
                                  { "RNDV_PIPELINE_ERROR_HANDLING", "y" } };
        for (size_t i = 0; !s && i < sizeof(mods) / sizeof(mods[0]); i++) s = ucp_config_modify(cfg, mods[i][0], mods[i][1]);
        pp.p.field_mask = UCP_PARAM_FIELD_FEATURES | UCP_PARAM_FIELD_MT_WORKERS_SHARED;
        pp.p.features = UCP_FEATURE_RMA | UCP_FEATURE_AMO32 | UCP_FEATURE_AMO64 | UCP_FEATURE_AM | UCP_FEATURE_WAKEUP;
        pp.p.mt_workers_shared = 1;
    } else if (c == '2' || c == '3') {
        size_t nlid = 3;
        s = ucp_config_read("MPI", NULL, &cfg);
        pp.p.field_mask = UCP_PARAM_FIELD_FEATURES | UCP_PARAM_FIELD_REQUEST_SIZE | UCP_PARAM_FIELD_REQUEST_INIT |
                          UCP_PARAM_FIELD_REQUEST_CLEANUP | UCP_PARAM_FIELD_TAG_SENDER_MASK |
                          UCP_PARAM_FIELD_MT_WORKERS_SHARED | UCP_PARAM_FIELD_ESTIMATED_NUM_EPS |
                          UCP_PARAM_FIELD_ESTIMATED_NUM_PPN | (1ULL << 9) /* UCP_PARAM_FIELD_NODE_LOCAL_ID */;
        if (c == '3') pp.p.field_mask |= 1ULL << 10;
        pp.p.features = UCP_FEATURE_TAG | UCP_FEATURE_RMA;  /* RMA: this test's puts */
        pp.p.request_size = 128;
        pp.p.request_init = req_init;
        pp.p.request_cleanup = req_cleanup;
        pp.p.tag_sender_mask = 0xffffff0000000000ULL;
        pp.p.mt_workers_shared = 0;
        pp.p.estimated_num_eps = 5;
        pp.p.estimated_num_ppn = 5;
        memcpy((char *)&pp + offsetof(ucp_params_t, name) + sizeof(const char *), &nlid, sizeof(nlid));
        wp->field_mask |= UCP_WORKER_PARAM_FIELD_FLAGS;
        wp->thread_mode = UCS_THREAD_MODE_SINGLE;
        wp->flags = UCP_WORKER_FLAG_IGNORE_REQUEST_LEAK;
    } else {
        s = ucp_config_read(NULL, NULL, &cfg);
        if (!s) s = ucp_config_modify(cfg, "TLS", "rc");
        pp.p.field_mask = UCP_PARAM_FIELD_FEATURES;
        pp.p.features = UCP_FEATURE_RMA | UCP_FEATURE_AM | UCP_FEATURE_WAKEUP;
    }
    if (!s) s = ucp_init(&pp.p, cfg, &ctx), ucp_config_release(cfg);
    if (!s) snprintf(first_init, sizeof(first_init), "%s", stub_init);
    return s;
}

ucp_worker_h plugin_worker(void) { return w; }  /* as an engine hands its worker to another library */

int plugin(char c, char *out, size_t n)
{
    int s = 0;
    if (c == 'i' || c == 'A' || (c >= '1' && c <= '4')) {
        ucp_worker_params_t wp;
        ucp_mem_map_params_t mp = { .field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | UCP_MEM_MAP_PARAM_FIELD_LENGTH,
                                    .address = buf, .length = sizeof(buf) };
        if (c == 'A') mp.field_mask |= UCP_MEM_MAP_PARAM_FIELD_FLAGS, mp.flags = UCP_MEM_MAP_ALLOCATE;
        if (c == '1') mp.field_mask |= UCP_MEM_MAP_PARAM_FIELD_FLAGS, mp.flags = 0;  /* as NIXL's memReg */
        ucp_am_handler_param_t ap = { .field_mask = UCP_AM_HANDLER_PARAM_FIELD_ID | UCP_AM_HANDLER_PARAM_FIELD_CB,
                                      .id = 7, .cb = am };
        s = make_ctx(c, &wp);
        if (!s) s = ucp_worker_create(ctx, &wp, &w);
        if (!s) s = ucp_worker_get_efd(w, &efd);
        if (!s) s = ucp_worker_set_am_recv_handler(w, &ap);
        if (!s) s = ucp_mem_map(ctx, &mp, &memh);
        if (!s) {
            ucp_worker_attr_t a = { .field_mask = UCP_WORKER_ATTR_FIELD_ADDRESS };
            void *rb; size_t rs;
            s = ucp_worker_query(w, &a);
            if (!s) memcpy(cached_addr, a.address, a.address_length), ucp_worker_release_address(w, a.address);
            if (!s) s = ucp_rkey_pack(ctx, memh, &rb, &rs);
            if (!s) memcpy(cached_rkey, rb, rs), ucp_rkey_buffer_release(rb);
        }
        if (!s) s = link_up(&ep, &rkey);
        if (!s) s = put(ep, rkey, 0);
    } else if (c == 'p') s = put(ep, rkey, 0);                      /* on the first endpoint */
    else if (c == 'n') { s = link_up(&ep2, &rkey2); if (!s) s = put(ep2, rkey2, 0); }
    else if (c == 'h') s = put(ep, rkey, 1);                        /* keep the request */
    else if (c == 'f') { ucp_request_free(held_req); held_req = NULL; }
    else if (c == 'R') {                                            /* a put whose callback sends again */
        ucp_request_param_t p = { .op_attr_mask = UCP_OP_ATTR_FIELD_MEMH | UCP_OP_ATTR_FIELD_USER_DATA |
                                                  UCP_OP_ATTR_FIELD_CALLBACK, .memh = memh, .cb.send = resend };
        ucs_status_ptr_t r = ucp_put_nbx(ep, buf, 8, 0, rkey, &p);
        s = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0;
    } else if (c == 'M') {                                          /* a put whose callback maps UCX-allocated memory */
        ucp_request_param_t p = { .op_attr_mask = UCP_OP_ATTR_FIELD_MEMH | UCP_OP_ATTR_FIELD_USER_DATA |
                                                  UCP_OP_ATTR_FIELD_CALLBACK, .memh = memh, .cb.send = map_from_cb };
        ucs_status_ptr_t r = ucp_put_nbx(ep, buf, 8, 0, rkey, &p);
        s = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0;
    } else if (c == 'P') {                                          /* a send in the app's request storage, left pending */
        ucp_request_param_t p = { .op_attr_mask = UCP_OP_ATTR_FIELD_MEMH | UCP_OP_ATTR_FIELD_REQUEST |
                                                  UCP_OP_ATTR_FIELD_CALLBACK, .memh = memh, .request = app_req,
                                  .cb.send = close_on_cancel };
        ucs_status_ptr_t r = ucp_put_nbx(ep, buf, 8, 0, rkey, &p);
        s = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0;
    } else if (c == 'q') s = cbx_runs;                              /* its callback's runs, status, close, map */
    else if (c == 'u') s = cbx_status;
    else if (c == 'v') s = cbx_close;
    else if (c == 'V') s = cbx_map;
    else if (c == 'x') {                                            /* returns once the thread is about to cancel */
        __atomic_store_n(&cancel_started, 0, __ATOMIC_SEQ_CST);
        s = pthread_create(&cancel_th, NULL, cancel_main, NULL);
        while (!s && !__atomic_load_n(&cancel_started, __ATOMIC_SEQ_CST)) sched_yield();
    }
    else if (c == 'y') { extern int stub_cancels; pthread_join(cancel_th, NULL); s = stub_cancels; }
    else if (c == 'z') { extern int stub_cancels; s = stub_cancels; }
    else if (c == '$') {                                            /* a device-list create, left waiting at the gate */
        s = pthread_create(&dev_th, NULL, dev_main, NULL);
        while (!s && !__atomic_load_n(&dev_started, __ATOMIC_SEQ_CST)) sched_yield();
        usleep(200000);
    }
    else if (c == '^') { pthread_join(dev_th, NULL); s = dev_status; }  /* its status */
    else if (c == '"') {                                            /* a thread with a file table of its own */
        __atomic_store_n(&private_up, 0, __ATOMIC_SEQ_CST);        /* (a copy: the event fd's file too) */
        s = pthread_create(&private_th, NULL, private_main, NULL);
        while (!s && !__atomic_load_n(&private_up, __ATOMIC_SEQ_CST)) sched_yield();
        if (!s) s = private_up < 0;
    }
    else if (c == '&') { extern int stub_dev_creates; s = stub_dev_creates; }  /* creates that reached UCX */
    else if (c == 'T') s = ucp_request_check_status(app_req);       /* a request in the app's storage: its status */
    else if (c == 'G') ucp_request_free(app_req);                  /* (misused) freed */
    else if (c == 'm') s = cb_map_status;                         /* the callback's ucp_mem_map status */
    else if (c == 'k') s = cb_puts * 100 + cb_put_status;          /* callbacks run, and their put's status */
    else if (c == 'c') { ucp_rkey_destroy(rkey); ucs_status_ptr_t r = ucp_ep_close_nbx(ep, NULL); s = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0; }
    else if (c == 'C') { ucp_rkey_destroy(rkey2); ucs_status_ptr_t r = ucp_ep_close_nb(ep2, UCP_EP_CLOSE_MODE_FORCE); s = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0; }
    else if (c == 'e') {                                            /* is efd the live worker's event fd? */
        extern int stub_efd;  /* UCX's own fd for the live worker */
        s = syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, efd, stub_efd) != 0;  /* the same open file */
    } else if (c == 'O') {                                          /* reconnect from the cached metadata */
        ucp_ep_params_t p = { .field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS, .address = (ucp_address_t *)cached_addr };
        s = ucp_ep_create(w, &p, &ep2);
        if (!s) s = ucp_ep_rkey_unpack(ep2, cached_rkey, &rkey2);
        if (!s) s = put(ep2, rkey2, 0);
    } else if (c == 'Q') s = put(ep2, rkey2, 0);                   /* on the endpoint 'O' made */
    else if (c == 'X') { extern int stub_fail_ep_create; stub_fail_ep_create = 1; }  /* the next endpoint create fails */
    else if (c == 'E') {                                            /* an epoll set watching the event fd */
        struct epoll_event ev = { .events = EPOLLIN, .data.u64 = 7 };
        epfd = epoll_create1(EPOLL_CLOEXEC);
        s = epoll_ctl(epfd, EPOLL_CTL_ADD, efd, &ev);
    } else if (c == 'S') {                                          /* the same, by the raw system call (as Go's runtime) */
        struct epoll_event ev = { .events = EPOLLIN, .data.u64 = 7 };
        if (epfd < 0) epfd = epoll_create1(EPOLL_CLOEXEC);
        s = syscall(SYS_epoll_ctl, epfd, EPOLL_CTL_ADD, efd, &ev);
    } else if (c == 'W') {                                          /* signal the worker: does the epoll set wake? */
        struct epoll_event ev = { 0 };
        uint64_t v;
        s = ucp_worker_signal(w);
        int n = s ? -1 : epoll_wait(epfd, &ev, 1, 2000);
        if (n == 1 && ev.data.u64 == 7) s = read(efd, &v, sizeof(v)) == sizeof(v) ? 0 : 3;  /* drained */
        else if (!s) s = 100 + n;
    }
    else if (c == 'Z') { s = close(epfd); epfd = -1; }              /* the app closes its epoll set */
    else if (c == ';') s = (epfd2 = dup(epfd)) < 0;                 /* a second number for the epoll set */
    else if (c == '_') {                                            /* the app closes its set's first number and a */
        int ne = epoll_create1(EPOLL_CLOEXEC);                      /* new epoll set of its own takes it */
        s = ne < 0 || close(epfd) || dup2(ne, epfd) != epfd || fcntl(epfd, F_SETFD, FD_CLOEXEC);
        if (ne >= 0) close(ne);
    } else if (c == '`') {                                          /* signal: does the set wake through epfd2? */
        struct epoll_event ev = { 0 };
        uint64_t v;
        s = ucp_worker_signal(w);
        int n = s ? -1 : epoll_wait(epfd2, &ev, 1, 2000);
        if (n == 1 && ev.data.u64 == 7) s = read(efd, &v, sizeof(v)) == sizeof(v) ? 0 : 3;
        else if (!s) s = 100 + n;
    } else if (c == '\'') {                                         /* entries in the set now at epfd's number */
        char path[64], line[256];
        snprintf(path, sizeof(path), "/proc/self/fdinfo/%d", epfd);
        FILE *f = fopen(path, "re");
        s = f ? 0 : -1;
        while (f && fgets(line, sizeof(line), f)) s += !strncmp(line, "tfd:", 4);
        if (f) fclose(f);
    }
    else if (c == 'Y') {                                            /* an epoll set watching a dup of the event fd */
        struct epoll_event ev = { .events = EPOLLIN, .data.u64 = 7 };
        epfd = epoll_create1(EPOLL_CLOEXEC);
        dupfd = dup(efd);
        s = dupfd < 0 ? -1 : epoll_ctl(epfd, EPOLL_CTL_ADD, dupfd, &ev);
    } else if (c == 'j') {                                          /* is the dup the live worker's event fd? */
        extern int stub_efd;
        s = syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, dupfd, stub_efd) != 0;
    }
    else if (c == '!') s = deny_kcmp(0);                          /* kcmp denied from now on */
    else if (c == '%') s = deny_kcmp(1);                          /* kcmp(KCMP_EPOLL_TFD) denied from now on */
    else if (c == 'o')                                              /* close-on-exec on the event fd, not on the dup */
        s = fcntl(efd, F_SETFD, FD_CLOEXEC) || (dupfd >= 0 && fcntl(dupfd, F_SETFD, 0));
    else if (c == '?')                                              /* and the other way round */
        s = fcntl(efd, F_SETFD, 0) || (dupfd >= 0 && fcntl(dupfd, F_SETFD, FD_CLOEXEC));
    else if (c == 'l')                                              /* close-on-exec: 1 on the event fd, 2 on the dup */
        s = (fcntl(efd, F_GETFD) & FD_CLOEXEC ? 1 : 0) | (dupfd >= 0 && fcntl(dupfd, F_GETFD) & FD_CLOEXEC ? 2 : 0);
    else if (c == 'r' || c == 'b') {                                /* the app closes its dup (r) or event fd (b); */
        int p[2], fd = c == 'r' ? dupfd : efd;                      /* a pipe of its own takes the number */
        s = pipe(p) || close(fd) || dup2(p[0], fd) != fd;
        if (!s) close(p[0]);
    } else if (c == 't' || c == 'a') {                              /* is the dup's (t) or event fd's (a) number still the pipe? */
        char path[64], l[64];
        snprintf(path, sizeof(path), "/proc/self/fd/%d", c == 't' ? dupfd : efd);
        ssize_t k = readlink(path, l, sizeof(l) - 1);
        s = k > 0 && (l[k] = 0, !strncmp(l, "pipe:", 5)) ? 0 : 1;
    }
    else if (c == '[') {                                            /* a worker of a context this library never saw */
        void *u = dlopen("libucp-x.so", RTLD_NOW | RTLD_NOLOAD);   /* (straight to UCX: untracked) */
        ucs_status_t (*in)(unsigned, unsigned, const ucp_params_t *, const ucp_config_t *, ucp_context_h *) =
            (ucs_status_t (*)(unsigned, unsigned, const ucp_params_t *, const ucp_config_t *, ucp_context_h *))dlsym(u, "ucp_init_version");
        ucs_status_t (*wc)(ucp_context_h, const ucp_worker_params_t *, ucp_worker_h *) =
            (ucs_status_t (*)(ucp_context_h, const ucp_worker_params_t *, ucp_worker_h *))dlsym(u, "ucp_worker_create");
        ucs_status_t (*ge)(ucp_worker_h, int *) = (ucs_status_t (*)(ucp_worker_h, int *))dlsym(u, "ucp_worker_get_efd");
        int *se = (int *)dlsym(u, "stub_efd"), keep = *se;
        ucp_params_t up = { .field_mask = UCP_PARAM_FIELD_FEATURES, .features = UCP_FEATURE_WAKEUP };
        ucp_worker_params_t uwp = { .field_mask = 0 };
        ucp_context_h uc;
        char dev[256];
        snprintf(dev, sizeof(dev), "%s", getenv("STUB_IBDEV"));
        setenv("STUB_IBDEV", "/dev/null", 1);                      /* no RDMA file: a context quiesce lets be */
        s = in(UCP_API_MAJOR, UCP_API_MINOR, &up, NULL, &uc);
        setenv("STUB_IBDEV", dev, 1);
        if (!s) s = wc(uc, &uwp, &untracked_w);
        if (!s) s = ge(untracked_w, &untracked_efd);
        *se = keep;
    } else if (c == ']') {                                          /* signal it: is its event fd readable? */
        uint64_t v;
        s = ucp_worker_signal(untracked_w);
        if (!s) s = read(untracked_efd, &v, sizeof(v)) == sizeof(v) ? 0 : 100;
    }
    else if (c == '}') s = link_up(&ep, &rkey);                  /* the first endpoint made again */
    else if (c == ':') { uint64_t v; while (read(dupfd, &v, sizeof(v)) == sizeof(v)) {} }  /* drain the dup (nonblocking) */
    else if (c == ')') {                                            /* ROWFILE: a row from the first address to the untracked worker's */
        void *u = dlopen("libucp-x.so", RTLD_NOW | RTLD_NOLOAD);
        ucs_status_t (*q)(ucp_worker_h, ucp_worker_attr_t *) = (ucs_status_t (*)(ucp_worker_h, ucp_worker_attr_t *))dlsym(u, "ucp_worker_query");
        ucp_worker_attr_t a = { .field_mask = UCP_WORKER_ATTR_FIELD_ADDRESS };
        FILE *f = fopen(getenv("ROWFILE"), "w");
        s = !f || q(untracked_w, &a);
        if (!s) {
            fprintf(f, "ucxa:");
            for (size_t i = 0; i < a.address_length; i++) fprintf(f, "%02x", (unsigned char)cached_addr[i]);
            fprintf(f, " ");
            for (size_t i = 0; i < a.address_length; i++) fprintf(f, "%02x", ((unsigned char *)a.address)[i]);
            fprintf(f, "\n");
            free(a.address);
        }
        if (f) fclose(f);
    } else if (c == '(') {                                          /* an endpoint to the first address, made only */
        ucp_ep_params_t p = { .field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS, .address = (ucp_address_t *)cached_addr };
        ucp_ep_h e;
        s = ucp_ep_create(w, &p, &e);
    }
    else if (c == '{') cbx_swap_efd = 1;                          /* the cancel callback puts a pipe at the event fd's number */
    else if (c == '<') cbx_newdup = 1;                            /* the cancel callback makes a new dup (after the release listed them) */
    else if (c == '>') { struct epoll_event ev = { 0 }; s = 100 + epoll_wait(epfd, &ev, 1, 2000); }  /* wait only */
    else if (c == '~') {                                            /* signal; does the dup's set wake? */
        struct epoll_event ev = { 0 };
        uint64_t v;
        s = ucp_worker_signal(w);
        int k = s ? -1 : epoll_wait(epfd, &ev, 1, 2000);
        s = k == 1 ? (read(dupfd, &v, sizeof(v)) == sizeof(v) ? 0 : 3) : 100 + k;
    }
    else if (c == '|') s = open(getenv("STUB_IBDEV"), O_RDONLY | O_CLOEXEC) < 0;  /* an RDMA file outside UCX */
    else if (c == '*') {                                            /* a mapping of the device, its file closed */
        int fd = open(getenv("STUB_IBDEV"), O_RDONLY | O_CLOEXEC);
        s = fd < 0 || mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd, 0) == MAP_FAILED;
        if (fd >= 0) close(fd);
    }
    else if (c == '+') s = open(getenv("PLAIN"), O_RDONLY | O_CLOEXEC) < 0;  /* a regular file, no device */
    else if (c == ',') {                                            /* a context made and cleaned up: none held after */
        ucp_params_t up = { .field_mask = UCP_PARAM_FIELD_FEATURES, .features = UCP_FEATURE_WAKEUP };
        ucp_context_h t;
        s = ucp_init(&up, NULL, &t);
        if (!s) ucp_cleanup(t);
    }
    else if (c == 'J') cbx_recycle = 1;                           /* the cancel callback recycles the dup's number */
    else if (c == 'N') {                                            /* does the pipe at the dup's number carry data? */
        char x = 'p', y = 0;
        s = recycle_w < 0 || write(recycle_w, &x, 1) != 1 || read(dupfd, &y, 1) != 1 || y != 'p';
    } else if (c == 'w') {                                          /* another worker, its event fd read */
        ucp_worker_params_t wp = { .field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE, .thread_mode = UCS_THREAD_MODE_MULTI };
        s = n_extra == 8 ? -1 : ucp_worker_create(ctx, &wp, &extra[n_extra]);
        if (!s) s = ucp_worker_get_efd(extra[n_extra], &extra_efd[n_extra]);
        if (!s) n_extra++;
    } else if (c == 'H' || c == 'I') {                              /* two fds free (H), or as before (I) */
        static struct rlimit was;
        struct rlimit r;
        int k = 0;
        DIR *d = opendir("/proc/self/fd");
        for (struct dirent *e; d && (e = readdir(d));) k += e->d_name[0] != '.';
        if (d) closedir(d);
        if (c == 'H') getrlimit(RLIMIT_NOFILE, &was), r = was, r.rlim_cur = k - 1 + 2;  /* k counted the dir's own fd */
        else r = was;
        s = setrlimit(RLIMIT_NOFILE, &r);
    }
    else if (c == 'D') {  /* grow both registry arrays with the original handles still live */
        ucp_config_t *configs[70];
        int made = 0;
        while (made < 70 && !(s = ucp_config_read(NULL, NULL, &configs[made]))) made++;
        if (put(ep2, rkey2, 0)) s = -1;
        while (made) ucp_config_release(configs[--made]);
    }
    else if (c == '5') { extern int stub_rkey_len; stub_rkey_len = 320; }  /* rkeys pack to 320 bytes from now */
    else if (c == '6') s = (int)progress_once(w);                  /* progress through the plugin's own wrapper */
    else if (c == 'd') s = ep2 == ep;                             /* the new endpoint got the old one's value */
    else if (c == '=') {                                            /* the latest init was given what the first was */
        extern char stub_init[];
        s = strcmp(first_init, stub_init) != 0;
        if (s) fprintf(stderr, "first init:  %s\nlatest init: %s\n", first_init, stub_init);
    }
    else if (c == '0') s = efd;                                    /* the app's numbers: the worker's event fd, */
    else if (c == '-') s = dupfd;                                  /* its dup ('Y'), */
    else if (c == '/') s = epfd;                                   /* and its epoll set ('E', 'Y') */
    else if (c == '#') { extern int stub_inits; s = stub_inits; }  /* inits that reached UCX */
    else if (c == '@') { extern int stub_ep_creates; s = stub_ep_creates; }  /* endpoint creates that reached UCX */
    else if (c == '7') { extern int stub_fail_mem_map; stub_fail_mem_map = 1; }  /* the next memory map fails */
    else if (c == '8') { extern int stub_fail_rkey_pack; stub_fail_rkey_pack = 1; }  /* the next rkey pack fails */
    else if (c == '9') { extern int stub_huge_address; stub_huge_address = 1; }  /* worker addresses no malloc holds */
    else if (c == 'g') {                                            /* a get on the endpoint 'O' made */
        ucp_request_param_t p = { .op_attr_mask = UCP_OP_ATTR_FIELD_MEMH, .memh = memh };
        ucs_status_ptr_t r = ucp_get_nbx(ep2, buf, 8, 0, rkey2, &p);
        s = UCS_PTR_IS_ERR(r) ? UCS_PTR_STATUS(r) : 0;
        if (UCS_PTR_IS_PTR(r)) ucp_request_free(r);
    }
    snprintf(out, n, "%d", s);
    return s;
}
"""

# Calls the plugin with each command and prints "<status> live=<ctx>,<worker>,<ep>,<memh>,<rkey>,<req> uaf=<n>".
WORKER = r"""
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char **argv)
{
    void *pl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!pl) { printf("no plugin: %s\n", dlerror()); return 1; }
    int (*plugin)(char, char *, size_t) = (int (*)(char, char *, size_t))dlsym(pl, "plugin");
    void *u = dlopen(argv[2], RTLD_NOW | RTLD_NOLOAD);
    int *live = (int *)dlsym(u, "stub_live"), *uaf = (int *)dlsym(u, "stub_uaf");
    /* argv[3]: a library loaded as Open MPI loads libopen-pal (global). */
    void *by = argc > 3 ? dlopen(argv[3], RTLD_NOW | RTLD_GLOBAL) : NULL;
    if (argc > 3 && !by) { printf("no library: %s\n", dlerror()); return 1; }
    printf("ready\n");
    fflush(stdout);
    char c, out[64];
    while (scanf(" %c", &c) == 1) {
        if (c == 'B' || c == 'U' || c == 'K' || c == 'L') {
            /* that library makes a context; or is handed the plugin's worker, and uses it (K: its
             * progress, a tail call; L: a fence, a call the library does not handle) */
            int (*make)(void) = (int (*)(void))dlsym(by, "opal_make");
            int (*use)(void *) = (int (*)(void *))dlsym(by, c == 'U' ? "opal_use" : c == 'K' ? "opal_progress" : "opal_fence");
            void *(*worker)(void) = (void *(*)(void))dlsym(pl, "plugin_worker");
            snprintf(out, sizeof(out), "%d", c == 'B' ? make() : use(worker()));
        } else plugin(c, out, sizeof(out));
        printf("%s live=%d,%d,%d,%d,%d,%d uaf=%d\n", out, live[1], live[2], live[3], live[4], live[5], live[6], *uaf);
        fflush(stdout);
    }
    return 0;
}
"""

# The worker, with the preloaded library's pthread_mutex_lock and _unlock
# passing through it first (an executable's exported definitions come
# first), to hold a ucp_worker_destroy on its own thread at the moment
# quiesce's drain has looked a worker up, as a scheduler may:
#   'D' starts a thread that destroys the worker. It is inside UCX (counted)
#   and waits, before it takes the library's record lock, until a thread
#   unlocks that lock with the gate closed (the drain has just read a
#   worker), or 0.5 s. The drain thread then waits until the destroy is done.
#   'F' prints whether that moment came (1) or the destroy went on alone (0).
WORKER_RACE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <pthread.h>
#include <semaphore.h>
#include <stdio.h>
#include <time.h>
static int (*real_lock)(pthread_mutex_t *), (*real_unlock)(pthread_mutex_t *);
static pthread_t destroyer;
static int armed;              /* 1 destroyer's next lock waits; 2 waiting; 3 done */
static pthread_mutex_t *held;  /* the lock the destroyer waits to take */
static sem_t go, done;
static __thread int probing;
static int fired;
static void (*destroy)(void);
static int (*gate_open)(void);

static void deadline(struct timespec *t, long ms)
{
    clock_gettime(CLOCK_REALTIME, t);
    t->tv_nsec += ms * 1000000L;
    t->tv_sec += t->tv_nsec / 1000000000L;
    t->tv_nsec %= 1000000000L;
}

int pthread_mutex_lock(pthread_mutex_t *x)
{
    if (!real_lock) *(void **)&real_lock = dlsym(RTLD_NEXT, "pthread_mutex_lock");
    if (__atomic_load_n(&armed, __ATOMIC_SEQ_CST) == 1 && pthread_equal(pthread_self(), destroyer)) {
        struct timespec t;
        held = x;
        __atomic_store_n(&armed, 2, __ATOMIC_SEQ_CST);
        deadline(&t, 500);
        sem_timedwait(&go, &t);
        int two = 2;
        __atomic_compare_exchange_n(&armed, &two, 3, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);  /* timed out: not fired */
    }
    return real_lock(x);
}

int pthread_mutex_unlock(pthread_mutex_t *x)
{
    if (!real_unlock) *(void **)&real_unlock = dlsym(RTLD_NEXT, "pthread_mutex_unlock");
    int r = real_unlock(x);
    if (__atomic_load_n(&armed, __ATOMIC_SEQ_CST) == 2 && x == held && !probing &&
        !pthread_equal(pthread_self(), destroyer)) {
        probing = 1;
        int open = gate_open();
        probing = 0;
        int two = 2;
        if (!open && __atomic_compare_exchange_n(&armed, &two, 3, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            struct timespec t;
            fired = 1;
            sem_post(&go);
            deadline(&t, 5000);
            sem_timedwait(&done, &t);
        }
    }
    return r;
}

static void *destroyer_main(void *a)
{
    (void)a;
    destroy();
    sem_post(&done);
    return NULL;
}

int main(int argc, char **argv)
{
    void *pl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!pl) { printf("no plugin: %s\n", dlerror()); return 1; }
    int (*plugin)(char, char *, size_t) = (int (*)(char, char *, size_t))dlsym(pl, "plugin");
    *(void **)&destroy = dlsym(pl, "race_destroy");
    *(void **)&gate_open = dlsym(pl, "race_gate_open");
    void *u = dlopen(argv[2], RTLD_NOW | RTLD_NOLOAD);
    int *live = (int *)dlsym(u, "stub_live"), *uaf = (int *)dlsym(u, "stub_uaf");
    sem_init(&go, 0, 0);
    sem_init(&done, 0, 0);
    printf("ready\n");
    fflush(stdout);
    char c, out[64];
    (void)argc;
    while (scanf(" %c", &c) == 1) {
        if (c == 'D') {
            __atomic_store_n(&armed, 1, __ATOMIC_SEQ_CST);
            pthread_create(&destroyer, NULL, destroyer_main, NULL);
            while (__atomic_load_n(&armed, __ATOMIC_SEQ_CST) == 1) sched_yield();  /* inside UCX, waiting */
            snprintf(out, sizeof(out), "0");
        } else if (c == 'F') {
            pthread_join(destroyer, NULL);
            snprintf(out, sizeof(out), "%d", fired);
        } else plugin(c, out, sizeof(out));
        printf("%s live=%d,%d,%d,%d,%d,%d uaf=%d\n", out, live[1], live[2], live[3], live[4], live[5], live[6], *uaf);
        fflush(stdout);
    }
    return 0;
}
"""

# Calls UCX has that the library does not handle, which HPC-X's
# libopen-pal.so.80 imports (it lists libucp.so.0 as needed) even when Open
# MPI runs pml=ob1 and never makes a UCX context. In a file of their own
# (no ucp.h: several are deprecated there), in the stub UCX.
UCP_OPAL = r"""
void ucp_context_print_info(void *c, void *f) { (void)c; (void)f; }
void *ucp_disconnect_nb(void *e) { (void)e; return 0; }
void ucp_ep_destroy(void *e) { (void)e; }
void *ucp_ep_flush_nb(void *e, unsigned f, void *cb) { (void)e; (void)f; (void)cb; return 0; }
void ucp_request_release(void *r) { (void)r; }
int stub_ok(void *p, int kind);
int ucp_worker_fence(void *w) { return stub_ok(w, 2) ? 0 : -1; }  /* on a destroyed worker: a use after free */
void *ucp_worker_flush_nb(void *w, unsigned f, void *cb) { (void)w; (void)f; (void)cb; return 0; }
int ucp_worker_get_address(void *w, void **a, unsigned long *n) { (void)w; (void)a; (void)n; return 0; }
"""

# A library that imports those calls, as libopen-pal does. opal_make makes
# a UCX context (as an MPI that did use UCX would); opal_use is handed a
# worker another object made and uses it (progress, then a fence).
OPAL = r"""
#include <string.h>
void ucp_context_print_info(void *c, void *f);
void *ucp_disconnect_nb(void *e);
void ucp_ep_destroy(void *e);
void *ucp_ep_flush_nb(void *e, unsigned f, void *cb);
void ucp_request_release(void *r);
int ucp_worker_fence(void *w);
void *ucp_worker_flush_nb(void *w, unsigned f, void *cb);
int ucp_worker_get_address(void *w, void **a, unsigned long *n);
int ucp_init_version(unsigned a, unsigned b, const void *params, const void *config, void **ctx);
unsigned ucp_worker_progress(void *w);
int opal_unused(int k, void *h)  /* never called: only imports */
{
    void *a = 0;
    unsigned long n = 0;
    switch (k) {
    case 0: ucp_context_print_info(h, 0); break;
    case 1: return ucp_disconnect_nb(h) != 0;
    case 2: ucp_ep_destroy(h); break;
    case 3: return ucp_ep_flush_nb(h, 0, 0) != 0;
    case 4: ucp_request_release(h); break;
    case 5: return ucp_worker_flush_nb(h, 0, 0) != 0;
    case 6: return ucp_worker_get_address(h, &a, &n);
    }
    return 0;
}
static void *opal_ctx;
int opal_make(void)
{
    char params[512];  /* a ucp_params_t with field_mask 0, whatever the headers' size */
    memset(params, 0, sizeof(params));
    return ucp_init_version(1, 0, params, 0, &opal_ctx);
}
int opal_use(void *w)
{
    ucp_worker_progress(w);
    return ucp_worker_fence(w);
}
/* Handed a worker, as opal_use: optimized, the progress is a tail call
 * (a jump), so UCX's caller looks like this function's caller. */
unsigned opal_progress(void *w) { return ucp_worker_progress(w); }
int opal_fence(void *w) { return ucp_worker_fence(w); }
"""

# Needs libopal-x.so and calls nothing in it: what a plugin's own needed
# library may be (a link to the importer, one step removed).
MID = r"""
int mid(void) { return 0; }
"""

# A plugin that also sends tagged messages: a call the library does not handle.
PLUGIN_TAG = PLUGIN + r"""
int tag_send(ucp_ep_h e) { return (int)(intptr_t)ucp_tag_send_nbx(e, buf, 1, 0, NULL); }
"""


# Which open file each of the app's numbers is, held from outside the
# worker: pidfd_getfd copies the file into this process (the parent, so
# Yama's ptrace_scope 1 allows it), and kcmp(KCMP_FILE) across the two
# processes later says whether the number is still that file. A number the
# shim dup2'd over, closed, or reopened fails, whatever the file there is.
_LIBC = ctypes.CDLL(None, use_errno=True)
_KCMP = {"x86_64": 312, "aarch64": 272}.get(os.uname().machine)
_PIDFD_GETFD = 438  # one number on every architecture
_KCMP_FILE = 0


class AppFds:
    def __init__(self, pid, fds):
        self.pid, self.pidfd, self.held = pid, os.pidfd_open(pid), {}
        for fd in fds:
            mine = _LIBC.syscall(_PIDFD_GETFD, self.pidfd, fd, 0)
            if mine < 0:
                raise OSError(ctypes.get_errno(), "pidfd_getfd %d of pid %d" % (fd, pid))
            self.held[fd] = (mine, self.cloexec(fd))

    def cloexec(self, fd):
        with open("/proc/%d/fdinfo/%d" % (self.pid, fd)) as f:
            for line in f:
                if line.startswith("flags:"):
                    return int(line.split()[1], 8) & 0o2000000 != 0
        return None

    def changed(self):
        """The numbers that are not the file they were (or lost or gained
        close-on-exec), each with why."""
        bad = {}
        for fd, (mine, cx) in self.held.items():
            r = _LIBC.syscall(_KCMP, os.getpid(), self.pid, _KCMP_FILE, mine, fd)
            if r != 0:
                bad[fd] = "another file" if r > 0 else "kcmp: %s" % os.strerror(ctypes.get_errno())
            elif self.cloexec(fd) != cx:
                bad[fd] = "close-on-exec changed"
        return bad

    def close(self):
        for mine, _ in self.held.values():
            os.close(mine)
        os.close(self.pidfd)


# Inject only into the UCX part of the test shim. Calls by the worker
# and its fake driver still use the real libc and kernel objects.
UCX_FD_PROBE = r"""
#include <sys/epoll.h>
static int ux_test_is(const char *name)
{
    const char *fault = getenv("UCX_FD_FAULT");
    return fault && !strcmp(fault, name);
}
static struct dirent *ux_test_read(DIR *d, const char *fn)
{
    if ((ux_test_is("task") && !strcmp(fn, "ux_private_tables")) ||
        (ux_test_is("aliases") && !strcmp(fn, "ux_fd_aliases")) ||
        (ux_test_is("sets") && !strncmp(fn, "ux_epoll", 8))) {
        errno = EIO;
        return NULL;
    }
    return readdir(d);
}
static ssize_t ux_test_link(const char *path, char *buf, size_t n)
{
    if (ux_test_is("links")) return errno = EACCES, -1;
    return readlink(path, buf, n);
}
static ssize_t ux_test_eio(void *c, char *p, size_t n)
{
    (void)c; (void)p; (void)n;
    return errno = EIO, -1;
}
static FILE *ux_test_open(const char *path, const char *mode)
{
    if (ux_test_is("fdinfo") && strstr(path, "/fdinfo/"))
        return fopencookie(NULL, "r", (cookie_io_functions_t){ .read = ux_test_eio });
    return fopen(path, mode);
}
static int ux_test_add(int ep, int op, int fd, struct epoll_event *ev)
{
    static int adds;
    adds++;
    if (ux_test_is("count")) {
        int f = open(getenv("UCX_ADD_LOG"), O_WRONLY | O_APPEND);
        if (f < 0 || write(f, "+", 1) != 1 || close(f)) abort();
    }
    if (ux_test_is("release") || (ux_test_is("load") && adds == 2))
        return errno = ENOMEM, -1;
    return epoll_ctl(ep, op, fd, ev);
}
static int ux_test_copied;
static void *ux_test_unshare(void *arg)
{
    if (syscall(436 /* close_range */, 0x7fffffffU, ~0U, 2U /* CLOSE_RANGE_UNSHARE */)) abort();
    __atomic_store_n(&ux_test_copied, 1, __ATOMIC_SEQ_CST);
    for (;;) pause();
    return arg;
}
static int ux_test_dup(int from, int to)
{
    static int copies;
    copies++;  /* release, rebuild, then release after the kcmp */
    if (ux_test_is("first") || (ux_test_is("later") && copies == 3))
        return errno = EINTR, -1;
    if (ux_test_is("copy") && copies == 3) {
        pthread_t t;
        if (pthread_create(&t, NULL, ux_test_unshare, NULL)) abort();
        while (!__atomic_load_n(&ux_test_copied, __ATOMIC_SEQ_CST)) sched_yield();
    }
    return dup2(from, to);
}
/* One failed allocation in the wrapper. Keep the provider and the
 * application on the real allocator. */
static int ux_test_nomem(const char *fn, const char *kind, size_t size)
{
    static int once, record;
    if (__atomic_load_n(&once, __ATOMIC_RELAXED)) return 0;
    if (!strcmp(fn, "ux_new_obj") && !strcmp(kind, "calloc")) {
        char tag[24];
        snprintf(tag, sizeof(tag), "record%d", __atomic_add_fetch(&record, 1, __ATOMIC_RELAXED));
        if (!ux_test_is(tag)) return 0;
    } else if (!((!strcmp(kind, "malloc") &&
                  ((size == 128 * sizeof(int) && ux_test_is("table")) ||
                   (size == 256 * sizeof(int) && ux_test_is("grow-table")))) ||
                 (!strcmp(kind, "realloc") &&
                  ((size == 64 * sizeof(void *) && ux_test_is("vector")) ||
                   (size == 128 * sizeof(void *) && ux_test_is("grow-vector")))) ||
                 (!strcmp(fn, "ux_keep_blob") && ux_test_is(kind)) ||
                 (!strcmp(fn, "ucp_config_modify") && ux_test_is("mods")) ||
                 (!strcmp(fn, "ucp_init_version") && ux_test_is("copy-mods")) ||
                 (!strcmp(fn, "ux_set_am") && ux_test_is("handler")))) return 0;
    if (__atomic_exchange_n(&once, 1, __ATOMIC_RELAXED)) return 0;
    errno = ENOMEM;
    return 1;
}
#define malloc(n) (ux_test_nomem(__func__, "malloc", (n)) ? NULL : malloc(n))
#define calloc(n, m) (ux_test_nomem(__func__, "calloc", (m)) ? NULL : calloc(n, m))
#define realloc(p, n) (ux_test_nomem(__func__, "realloc", (n)) ? NULL : realloc(p, n))
#define readdir(d) ux_test_read((d), __func__)
#define readlink ux_test_link
#define fopen ux_test_open
#define epoll_ctl ux_test_add
#define dup2 ux_test_dup
#include "nvsnap_ucx.c"
#undef realloc
#undef calloc
#undef malloc
#undef dup2
#undef epoll_ctl
#undef fopen
#undef readlink
#undef readdir
"""


class UcxRelease(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = t = tempfile.mkdtemp()
        os.chmod(t, 0o755)
        ib = os.path.join(t, "ib")
        os.mkdir(ib)
        cls.dev = os.path.join(ib, "uverbs0")
        open(cls.dev, "w").close()
        cls.plain = os.path.join(t, "plain.txt")  # a regular file: no device class CRIU refuses
        with open(cls.plain, "w") as f:
            f.write("x")

        def cc(*args):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, *args], check=True)
        for name, text in (("stub.c", STUB + CUDA_RETAIN), ("ucp.c", UCP), ("ucp-opal.c", UCP_OPAL), ("plugin.c", PLUGIN),
                           ("plugin-tag.c", PLUGIN_TAG), ("worker.c", WORKER), ("worker-race.c", WORKER_RACE),
                           ("opal.c", OPAL), ("mid.c", MID)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c"))
        cc("-shared", "-fPIC", "-Wl,-soname,libucp-x.so", "-o", os.path.join(t, "libucp-x.so"), os.path.join(t, "ucp.c"),
           os.path.join(t, "ucp-opal.c"))
        # Needed entries are kept though nothing in them is called (--no-as-needed), as libopen-pal keeps libucp.
        cc("-shared", "-fPIC", "-Wl,-soname,libopal-x.so", "-o", os.path.join(t, "libopal-x.so"), os.path.join(t, "opal.c"),
           "-L" + t, "-Wl,--no-as-needed", "-l:libucp-x.so", "-Wl,-rpath," + t)
        cc("-shared", "-fPIC", "-Wl,-soname,libmid-x.so", "-o", os.path.join(t, "libmid-x.so"), os.path.join(t, "mid.c"),
           "-L" + t, "-Wl,--no-as-needed", "-l:libopal-x.so", "-Wl,-rpath," + t)
        for p in ("plugin", "plugin-tag"):
            cc("-shared", "-fPIC", "-o", os.path.join(t, p + ".so"), os.path.join(t, p + ".c"), "-L" + t,
               "-l:libucp-x.so", "-Wl,-rpath," + t, "-lpthread")
        # The plugin with the importer in its needed closure, two steps down (plugin -> libmid -> libopal).
        cc("-shared", "-fPIC", "-o", os.path.join(t, "plugin-mid.so"), os.path.join(t, "plugin.c"), "-L" + t,
           "-Wl,--no-as-needed", "-l:libmid-x.so", "-l:libucp-x.so", "-Wl,-rpath," + t, "-lpthread")
        # NCCL's verbs library (gpushare's fake of it), whose "connect", the
        # last step of a remap, fails with CONNECT_FAIL set, and whose fence
        # (the last step of a quiesce) is busy while the file FENCE_FAIL
        # names exists.
        with open(os.path.join(t, "shim.c"), "w") as f:
            # Each replace must apply (an edit of SHIM in test_rdma_nccl.py
            # once left the fence unchanged here, and the refusal unseen).
            assert SHIM.count(FENCE_HEAD) == 1 and SHIM.count(CONNECT_OK) == 1
            f.write(SHIM.replace(
                FENCE_HEAD,
                FENCE_HEAD + '\n    if (getenv("FENCE_FAIL") && !access(getenv("FENCE_FAIL"), F_OK)) { snprintf(r, n, "err busy"); '
                'return -1; }').replace(
                CONNECT_OK,
                'int nvsnap_ibv_connect(const char *p, char *r, size_t n)\n{\n    (void)p;\n'
                '    if (getenv("CONNECT_FAIL")) { snprintf(r, n, "err connect refused"); return -1; }\n'
                '    snprintf(r, n, "ok");\n    return 0;\n}'))
        os.mkdir(os.path.join(t, "shim"))
        cc("-shared", "-fPIC", "-Wl,-soname,libnvsnap_ibv.so", "-o", os.path.join(t, "shim", "libnvsnap_ibv.so"),
           os.path.join(t, "shim.c"))
        cc("-o", os.path.join(t, "worker"), os.path.join(t, "worker.c"), "-ldl")
        cc("-rdynamic", "-o", os.path.join(t, "worker-race"), os.path.join(t, "worker-race.c"), "-ldl", "-lpthread")
        cc("-fpatchable-function-entry=4", "-shared", "-fPIC", "-DGPUSHARE_RDMA_DIR=\"%s/\"" % ib,
           "-o", os.path.join(t, "libnvsnap_gpushare.so"), os.path.join(SRC, "gpushare.c"), "-ldl", "-lpthread")
        with open(os.path.join(SRC, "gpushare.c")) as f:
            shim = f.read()
        include = '#include "nvsnap_ucx.c"'
        assert shim.count(include) == 1
        probe = os.path.join(t, "ucx-fd-probe.c")
        with open(probe, "w") as f:
            f.write(shim.replace(include, UCX_FD_PROBE))
        cc("-fpatchable-function-entry=4", "-shared", "-fPIC", '-DGPUSHARE_RDMA_DIR="%s/"' % ib,
           "-o", os.path.join(t, "ucx-fd-probe.so"), probe, "-ldl", "-lpthread")
        for f in os.listdir(t):
            os.chmod(os.path.join(t, f), 0o755)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def start(self, plugin="plugin.so", worker="worker", extra=None, stderr=None, **more_env):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_IBDEV=self.dev,
                   LD_PRELOAD=os.path.join(self.tmp, "ucx-fd-probe.so" if "UCX_FD_FAULT" in more_env
                                           else "libnvsnap_gpushare.so"), **more_env)
        self.w = subprocess.Popen([os.path.join(self.tmp, worker), os.path.join(self.tmp, plugin),
                                   os.path.join(self.tmp, "libucp-x.so")] +
                                  ([os.path.join(self.tmp, extra)] if extra else []), env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True)
        self.addCleanup(self.w.wait)
        self.addCleanup(self.w.kill)
        self.addCleanup(self.w.stdin.close)
        self.addCleanup(self.w.stdout.close)
        self.assertEqual(self.reply("start"), "ready")

    def reply(self, what, timeout=60):
        # One line from the worker, or the test fails (and the worker is
        # killed) after timeout s: a call that hangs is reported, not waited
        # on for good.
        box = []
        t = threading.Thread(target=lambda: box.append(self.w.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            self.w.kill()
            t.join(5)
            self.fail("no reply from the worker to %r in %d s" % (what, timeout))
        return box[0].strip()

    def do(self, c):
        self.w.stdin.write(c + "\n")
        self.w.stdin.flush()
        return self.reply(c)

    def ctl(self, cmd, timeout=30):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        s.settimeout(timeout)
        s.connect("\0nvsnap-gpushare.%d" % self.w.pid)
        s.send(cmd.encode() + b"\0")
        rep = s.recv(4096).rstrip(b"\0").decode()
        s.close()
        return rep

    def rdma_open(self):
        n = 0
        for fd in os.listdir("/proc/%d/fd" % self.w.pid):
            try:
                n += os.readlink("/proc/%d/fd/%s" % (self.w.pid, fd)) == self.dev
            except OSError:
                pass
        return n

    def blockers(self):
        """What CRIU cannot dump, from the worker's procfs: its open files
        under the RDMA device directory, and its mappings of them."""
        d = os.path.dirname(self.dev) + "/"
        n = 0
        for fd in os.listdir("/proc/%d/fd" % self.w.pid):
            try:
                n += os.readlink("/proc/%d/fd/%s" % (self.w.pid, fd)).startswith(d)
            except OSError:
                pass
        with open("/proc/%d/maps" % self.w.pid) as f:
            m = sum(" " + d in line for line in f)
        return n, m

    def release_checked(self):
        """ "release", and procfs after it: an "ok" leaves nothing CRIU cannot dump."""
        rep = self.ctl("release")
        if rep.startswith("ok"):
            self.assertEqual(self.blockers(), (0, 0), "release answered ok with a CRIU blocker in procfs: " + rep)
        return rep

    def cycle(self, rebind=True):
        """A suspend in place, as the tool drives it: UCX goes at "release",
        comes back held at "load", and runs again at "remap" (with peers'
        maps, here this process's own) or "resume"."""
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.rdma_open(), 0)  # what CRIU could not dump is gone
        self.assertEqual(self.do("s"), "0 live=0,0,0,0,0,0 uaf=0")
        self.assertTrue(self.ctl("load").startswith("ok"))
        if rebind:
            m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
            self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
            self.assertTrue(self.ctl("remap " + m).startswith("ok"))
        else:
            self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_registry_allocation_failure_leaves_no_untracked_provider_object(self):
        for fault, live in (("record1", "0,0,0,0,0,0"), ("vector", "0,0,0,0,0,0"), ("table", "0,0,0,0,0,0"),
                            ("record2", "0,0,0,0,0,0"), ("record3", "1,0,0,0,0,0"), ("handler", "1,1,0,0,0,0"),
                            ("record4", "1,1,0,0,0,0"), ("record5", "1,1,0,1,0,0"), ("record6", "1,1,1,1,0,0")):
            with self.subTest(fault=fault):
                self.start(UCX_FD_FAULT=fault)
                self.assertEqual(self.do("i"), "-4 live=%s uaf=0" % live)  # UCS_ERR_NO_MEMORY
                if live.startswith("0,"):
                    self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
                    self.cycle()
                self.doCleanups()

    def test_registry_growth_failure_preserves_the_old_handles(self):
        for fault in ("grow-vector", "grow-table"):
            with self.subTest(fault=fault):
                self.start(UCX_FD_FAULT=fault)
                self.assertTrue(self.do("i").startswith("0 "))
                self.cycle()  # handles now require translation
                self.assertEqual(self.do("n"), "0 live=1,1,1,1,1,0 uaf=0")
                self.assertEqual(self.do("D"), "-4 live=1,1,1,1,1,0 uaf=0")
                self.assertEqual(self.do("D"), "0 live=1,1,1,1,1,0 uaf=0")
                self.cycle(rebind=False)
                self.assertEqual(self.do("n"), "0 live=1,1,1,1,1,0 uaf=0")
                self.doCleanups()

    def test_missing_rebuild_metadata_refuses_capture_and_leaves_ucx_running(self):
        for fault in ("mods", "copy-mods", "malloc", "realloc"):
            with self.subTest(fault=fault):
                self.start(UCX_FD_FAULT=fault)
                self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
                self.assertIn("out of memory", self.ctl("quiesce"))
                self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")
                self.doCleanups()

    def test_release_then_rebuild(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.rdma_open(), 1)
        self.cycle(rebind=False)
        # Context, worker, memory map back; endpoint and rkey not.
        self.assertEqual(self.do("s"), "0 live=1,1,0,1,0,0 uaf=0")
        self.assertEqual(self.rdma_open(), 1)
        self.assertEqual(self.do("e"), "0 live=1,1,0,1,0,0 uaf=0")  # the app's event fd is the new worker's
        self.assertEqual(self.do("p"), "-25 live=1,1,0,1,0,0 uaf=0")  # dead: UCS_ERR_CONNECTION_RESET
        # A new endpoint (UCX reuses the old one's address) works, under a value of its own.
        self.assertEqual(self.do("n"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("d"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("p"), "-25 live=1,1,1,1,1,0 uaf=0")  # the old one is still dead
        self.assertEqual(self.do("c"), "0 live=1,1,1,1,1,0 uaf=0")    # and closes without reaching UCX
        # A second round.
        self.cycle(rebind=False)
        self.assertEqual(self.do("e"), "0 live=1,1,0,1,0,0 uaf=0")  # still, after a second rebuild
        self.assertEqual(self.do("C"), "0 live=1,1,0,1,0,0 uaf=0")  # a dead one closes through the older call too
        self.assertEqual(self.do("n"), "0 live=1,1,1,1,1,0 uaf=0")

    def watched_worker(self, fault, **env):
        self.start(UCX_FD_FAULT=fault, **env)
        for cmd in ("i", "E", "W"):
            self.assertEqual(self.do(cmd), "0 live=1,1,1,1,1,0 uaf=0")

    def test_ucx_one_watch_is_added_once_per_replacement(self):
        # The second release scan sees the first scan's retained dup.
        # Adding through both dups would hide the error behind EEXIST.
        with tempfile.NamedTemporaryFile() as calls:
            self.watched_worker("count", UCX_ADD_LOG=calls.name)
            self.cycle()
            self.assertEqual(calls.read(), b"++", "one add on the stand-in, one on the new worker")
            self.assertEqual(self.do("W").split()[0], "0")

    def test_ucx_an_incomplete_scan_refuses_before_destroying_anything(self):
        for fault in ("task", "aliases", "sets", "links", "fdinfo"):
            with self.subTest(fault=fault):
                self.watched_worker(fault)
                self.assertEqual(self.ctl("quiesce"), "ok quiesced")
                rep = self.ctl("release")
                self.assertTrue(rep.startswith("err UCX cannot be released"), rep)
                if fault == "task":
                    self.assertIn("/proc/self/task", rep)
                self.assertEqual(self.rdma_open(), 1)
                self.assertTrue(self.ctl("resume").startswith("ok"))
                self.assertEqual(self.do("W"), "0 live=1,1,1,1,1,0 uaf=0")
                self.doCleanups()

    def test_ucx_watch_add_failure_never_reopens_a_broken_worker(self):
        for fault in ("release", "load"):
            with self.subTest(fault=fault):
                self.watched_worker(fault)
                self.assertEqual(self.ctl("quiesce"), "ok quiesced")
                if fault == "load":
                    self.assertTrue(self.ctl("release").startswith("ok"))
                self.assertIn("process must be replaced", self.ctl(fault))
                for cmd in ("load", "resume"):
                    self.assertIn("process must be replaced", self.ctl(cmd))
                self.doCleanups()

    def test_ucx_a_failed_stand_in_swap_never_loses_a_worker_watch(self):
        for fault in ("first", "later"):
            with self.subTest(fault=fault):
                self.watched_worker(fault)
                if fault == "later":
                    self.cycle()
                self.assertEqual(self.ctl("quiesce"), "ok quiesced")
                self.assertIn("process must be replaced", self.ctl("release"))
                self.assertIn("process must be replaced", self.ctl("load"))
                self.doCleanups()

    def test_ucx_private_copy_during_the_worker_swap_cannot_report_success(self):
        self.watched_worker("copy")
        self.cycle()
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertIn("process must be replaced", self.ctl("release"))
        self.assertIn("process must be replaced", self.ctl("load"))

    def test_an_epoll_set_watching_the_event_fd_wakes_after_a_rebuild(self):
        # The app put the worker's event fd in its own epoll set before the
        # release. The number is kept across the rebuild; the set must still
        # watch it (an epoll entry belongs to the file the number had).
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("E"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("W"), "0 live=1,1,1,1,1,0 uaf=0")  # wakes before the release
        self.cycle()
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0", "the app's epoll set missed the rebuilt worker's signal")
        self.cycle()
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0", "after a second rebuild")
        self.assertEqual(self.do("Z"), "0 live=1,1,0,1,0,0 uaf=0")  # a set the app closed is not added to again
        self.cycle()
        self.assertEqual(self.do("e"), "0 live=1,1,0,1,0,0 uaf=0")

    def number(self, c):
        n = int(self.do(c).split()[0])
        self.assertGreaterEqual(n, 0, c)
        return n

    def hold(self, *fds):
        ids = AppFds(self.w.pid, fds)
        self.addCleanup(ids.close)
        return ids

    def test_a_thread_with_its_own_file_table_refuses_the_release_untouched(self):
        # Sweep of the 2026-12-14 external review (private fd tables): a
        # thread's own table (here a copy, so it holds the worker's event
        # fd's file) is out of the library's reach: what it holds of the
        # event fd (a dup, an epoll set watching it) could not be moved to
        # a rebuilt worker and would stop waking. "release" refuses with
        # nothing destroyed, and the workload runs on.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do('"'), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        rep = self.ctl("release")
        self.assertTrue(rep.startswith("err ucx-efd-aliases:"), rep)
        self.assertIn("a file table of its own", rep)
        self.assertEqual(self.rdma_open(), 1)  # nothing was destroyed
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("s"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_a_ucx_refusal_after_the_verbs_fence_never_runs_again(self):
        # A peer may already have destroyed its queue pairs. This rank
        # skipped verbs suspend so it cannot reconnect to their replacements.
        self.start_rank("nccl+ucx")
        self.assertTrue(self.do("Y").startswith("0 "))  # dup the UCX event fd
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("err ucx-efd-aliases:"))
        for cmd in ("resume", "resume hold", "open", "hold", "step", "quiesce", "release"):
            self.assertIn("cannot run again", self.ctl(cmd), cmd)

    def test_a_dup_of_the_event_fd_refuses_the_release_and_no_app_number_is_touched(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("Y"), "0 live=1,1,1,1,1,0 uaf=0")
        efd, dup, ep = self.number("0"), self.number("-"), self.number("/")
        ids = self.hold(efd, dup, ep, 0, 1, 2)
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        rep = self.ctl("release")
        self.assertTrue(rep.startswith("err ucx-efd-aliases:"), rep)
        self.assertIn("event fd %d" % efd, rep)
        self.assertIn("dup(s) %d" % dup, rep)
        self.assertEqual(ids.changed(), {}, "release")
        self.assertEqual(self.rdma_open(), 1)  # nothing was destroyed
        self.assertEqual(self.do("s"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(ids.changed(), {}, "resume")
        self.assertEqual(self.do("j"), "0 live=1,1,1,1,1,0 uaf=0", "the dup is not the worker's event fd")
        self.assertEqual(self.do("W"), "0 live=1,1,1,1,1,0 uaf=0", "the dup's epoll set no longer wakes")
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_a_dup_made_while_released_fails_the_rebuild_and_is_left_alone(self):
        # The app dups the stand-in while released (it holds the event fd's
        # number): the rebuild must not dup2 the new worker's file over it.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("Y"), "0 live=0,0,0,0,0,0 uaf=0")
        efd, dup, ep = self.number("0"), self.number("-"), self.number("/")
        ids = self.hold(efd, dup, ep)
        rep = self.ctl("load")
        self.assertTrue(rep.startswith("err"), rep)
        self.assertEqual(ids.changed(), {}, "load")

    def test_without_dups_release_rollback_and_rebuild_leave_the_apps_numbers_alone(self):
        # The app's epoll set and its stdio stay the files they were at
        # every step, the moment UCX's close of its event fd returns
        # (DESTROY_HOOK) included, over three cycles; the set wakes after
        # each rebuild.
        hook = os.path.join(self.tmp, "hook-%d" % threading.get_ident())
        os.mkdir(hook)
        self.addCleanup(shutil.rmtree, hook, True)
        for f in ("at", "go"):
            os.mkfifo(os.path.join(hook, f))
        self.start(DESTROY_HOOK=hook)
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("E"), "0 live=1,1,1,1,1,0 uaf=0")
        ids = self.hold(self.number("/"), 0, 1, 2)
        for k in range(3):
            self.assertEqual(self.ctl("quiesce"), "ok quiesced", k)
            box = []
            t = threading.Thread(target=lambda: box.append(self.ctl("release")), daemon=True)
            t.start()
            with open(os.path.join(hook, "at"), "rb") as f:
                self.assertEqual(f.read(1), b"x")
            self.assertEqual(ids.changed(), {}, "inside the worker destroy, cycle %d" % k)
            with open(os.path.join(hook, "go"), "wb") as f:
                f.write(b"g")
            t.join(30)
            self.assertTrue(box and box[0].startswith("ok"), box)
            self.assertEqual(ids.changed(), {}, "release, cycle %d" % k)
            self.assertTrue(self.ctl("load").startswith("ok"))
            self.assertEqual(ids.changed(), {}, "load, cycle %d" % k)
            self.assertTrue(self.ctl("remap").startswith("ok"))
            self.assertTrue(self.ctl("resume").startswith("ok"))
            self.assertEqual(ids.changed(), {}, "resume, cycle %d" % k)
            self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0", "cycle %d" % k)
            self.assertEqual(self.do("e"), "0 live=1,1,0,1,0,0 uaf=0", "cycle %d" % k)

    def test_an_epoll_number_the_app_reuses_during_the_release_is_left_alone(self):
        # Design 4188-4189 R1': the release found the app's epoll set on the
        # event fd (at two numbers of the app's). Inside UCX's worker
        # destroy, before the stand-in is added, the app closes the first
        # number and a new epoll set of its own takes it. The new set gets
        # nothing; the set found keeps the stand-in (through the library's
        # dup), and wakes after the rebuild.
        hook = os.path.join(self.tmp, "hook-reuse-%d" % threading.get_ident())
        os.mkdir(hook)
        self.addCleanup(shutil.rmtree, hook, True)
        for f in ("at", "go"):
            os.mkfifo(os.path.join(hook, f))
        self.start(DESTROY_HOOK=hook)
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("E"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do(";"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        box = []
        t = threading.Thread(target=lambda: box.append(self.ctl("release")), daemon=True)
        t.start()
        with open(os.path.join(hook, "at"), "rb") as f:
            self.assertEqual(f.read(1), b"x")
        self.assertEqual(self.do("_").split()[0], "0")  # the app's new set at the first number
        new = AppFds(self.w.pid, [self.number("/")])
        self.addCleanup(new.close)
        with open(os.path.join(hook, "go"), "wb") as f:
            f.write(b"g")
        t.join(30)
        self.assertTrue(box and box[0].startswith("ok"), box)
        self.assertEqual(self.do("'").split()[0], "0", "the app's new epoll set was given the stand-in")
        self.assertEqual(new.changed(), {})
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("'").split()[0], "0", "the app's new epoll set was given the rebuilt event fd")
        self.assertEqual(new.changed(), {})
        self.assertEqual(self.do("`"), "0 live=1,1,0,1,0,0 uaf=0", "the set found no longer wakes")

    def test_the_library_holds_no_dup_of_an_epoll_set_after_a_cycle(self):
        # The library's dups of the app's sets are dropped at the end of
        # the release and of the rebuild: none is left (none dumped).
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("E"), "0 live=1,1,1,1,1,0 uaf=0")

        def sets():
            n = 0
            for fd in os.listdir("/proc/%d/fd" % self.w.pid):
                try:
                    n += os.readlink("/proc/%d/fd/%s" % (self.w.pid, fd)) == "anon_inode:[eventpoll]"
                except OSError:
                    pass
            return n
        before = sets()
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(sets(), before, "after the release")
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertEqual(sets(), before, "after the rebuild")
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0")

    def test_with_kcmp_denied_the_release_refuses_and_the_dup_still_wakes(self):
        # A runtime profile without kcmp: the app's dup of the worker's event
        # fd cannot be told from other files. The release must refuse (the
        # capture falls back), not report success and leave the dup on a file
        # nothing signals again. Rolled back, the dup's epoll set wakes.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("Y"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("!"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        rep = self.ctl("release")
        self.assertTrue(rep.startswith("err") and "kcmp" in rep, rep)
        self.assertEqual(self.rdma_open(), 1)  # nothing was destroyed
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("W"), "0 live=1,1,1,1,1,0 uaf=0", "the dup's epoll set no longer wakes")
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_with_only_epoll_kcmp_denied_the_release_refuses(self):
        # kcmp(KCMP_EPOLL_TFD) alone refused: an epoll entry for the event
        # fd's number cannot be told from one left by another file that had
        # the number. Refuse, not guess.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("E"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("%"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        rep = self.ctl("release")
        self.assertTrue(rep.startswith("err") and "kcmp" in rep, rep)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("W"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_with_kcmp_denied_at_the_rebuild_a_number_the_app_reused_is_left_alone(self):
        # kcmp works at the release and is refused by the rebuild. While
        # released the app dup'ed the stand-in, closed the dup and a pipe of
        # its own took the number. The rebuild cannot prove which numbers are
        # the stand-in's: it must fail, not dup2 the new worker's event fd
        # over the pipe and report success.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("Y"), "0 live=0,0,0,0,0,0 uaf=0")
        self.assertEqual(self.do("r"), "0 live=0,0,0,0,0,0 uaf=0")
        self.assertEqual(self.do("!"), "0 live=0,0,0,0,0,0 uaf=0")
        rep = self.ctl("load")
        self.assertTrue(rep.startswith("err"), rep)
        # (the failed rebuild leaves what it made held, as any failed step: UCX work keeps waiting)
        self.assertEqual(self.do("t"), "0 live=1,1,0,0,0,0 uaf=0", "the app's pipe was replaced")

    def assert_poisoned_load(self, fail, after_first):
        """A rebuild that fails part way (fail: the plugin command that
        makes a step of it fail) leaves UCX half made again: the load says
        the process must be replaced, every later load and resume refuses
        at once, and nothing (a remap with a map included) makes anything (no second ucp_init into
        the live context, no map over the live handle, no worker over a
        closed stand-in)."""
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("#"), "1 live=1,1,1,1,1,0 uaf=0")  # ucp_init calls
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do(fail), "0 live=0,0,0,0,0,0 uaf=0")
        rep = self.ctl("load")
        self.assertTrue(rep.startswith("err UCX could not be made again (") and rep.endswith(
            "it is half made again and never rebuilt: the process must be replaced"), rep)
        self.assertEqual(self.do("s"), "0 " + after_first, "what the failed rebuild made")
        for cmd in ("load", "resume", "load"):
            rep = self.ctl(cmd)
            self.assertIn("err UCX could not be made again before (see the log): it is half made again and never "
                          "rebuilt: the process must be replaced", rep, cmd)
            self.assertEqual(self.do("#"), "2 " + after_first, "%s made UCX objects on half a UCX" % cmd)
        # A remap with the peers' map (here this process's own) revives no
        # endpoint on half a UCX.
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        self.assertTrue(self.ctl("fabmap " + m).startswith("ok"))
        rep = self.ctl("remap " + m)
        self.assertIn("the process must be replaced", rep)
        self.assertEqual(self.do("#"), "2 " + after_first, "remap made UCX objects on half a UCX")

    def test_a_dup_made_in_a_cancel_callback_fails_the_release_and_is_left_alone(self):
        # Review of #4188: a dup of the worker's event fd made after the
        # release listed the dups (in the forced close's cancel callback),
        # watched by a new epoll set. The dup is the app's: it is never
        # written over, and UCX, half released by then, is never "ok".
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("P"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("<"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        rep = self.ctl("release", timeout=10)
        self.assertTrue(rep.startswith("err ucx-efd-aliases:") and "the process must be replaced" in rep, rep)
        self.assertEqual(self.do("q").split()[0], "1")  # the callback ran
        self.assertEqual(self.do("j").split()[0], "0", "the dup is not the worker's event fd any more")
        self.assertIn("the process must be replaced", self.ctl("load"))

    def test_a_pipe_a_callback_puts_at_the_apps_number_is_left_alone(self):
        # Review of #4188: after a rebuild the app's number is a dup of
        # UCX's; a cancel callback puts a pipe of its own there during the
        # release. The pipe is never written over, through the rebuild.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle(rebind=False)
        self.assertEqual(self.do("}"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("P"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("{"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        rep = self.ctl("release", timeout=10)
        self.assertTrue(rep.startswith("ok"), rep)
        self.assertEqual(self.do("q"), "1 live=0,0,0,0,0,0 uaf=0")
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("a"), "0 live=1,1,0,1,0,0 uaf=0", "the app's pipe was replaced")

    def test_an_exchange_that_cannot_be_opened_leaves_no_peer_rows(self):
        # Review of #4188: a remap whose exchange file could not be opened
        # kept the previous exchange's rows; an endpoint the app made after
        # the resume was rebound from them. Here a row maps the first
        # address to a worker that outlives every cycle (made outside this
        # library), so a stale row is seen as an endpoint that connects.
        rows = os.path.join(self.tmp, "rows-%d" % os.getpid())
        self.start(ROWFILE=rows)
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("["), "0 live=2,2,1,1,1,0 uaf=0")
        self.assertEqual(self.do(")"), "0 live=2,2,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        rep = self.ctl("remap " + rows)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertTrue(self.do("(").startswith("0 "), "the row was not used (remap: %s)" % rep)
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        rep = self.ctl("remap " + rows + ".missing")
        self.assertTrue(rep.startswith("err read "), rep)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        rep = self.do("(")
        self.assertFalse(rep.startswith("0 "), "a row of an earlier exchange rebound the address: " + rep)

    def put_waits(self, wait=3.0):
        """Send a put; True when it is still held at the UCX gate after
        wait seconds (the worker's thread in futex), else its reply."""
        self.w.stdin.write("Q\n")
        self.w.stdin.flush()
        box = []
        th = threading.Thread(target=lambda: box.append(self.w.stdout.readline()), daemon=True)
        th.start()
        self.addCleanup(self.w.kill)  # first: a reader left in readline holds stdout's lock
        th.join(wait)
        if not th.is_alive():
            return box[0].strip()
        self.assertTrue(blocked_in_futex(self.w.pid), "the put neither replied nor waits at the gate")
        self._held_put = (th, box)
        return True

    def start_fence_fail(self):
        """A UCX rank whose NCCL verbs library (the fake) is busy at the
        quiesce's last step once refuse_quiesce() is called: a quiesce that
        refuses after it held UCX work. (An RDMA file outside UCX refused
        here before; with UCX contexts held it cannot be told from UCX's,
        and only the release's fence refuses it.)"""
        flag = os.path.join(self.tmp, "fence-fail-%d" % threading.get_ident())
        self.addCleanup(lambda: os.path.exists(flag) and os.unlink(flag))
        self.start(extra=os.path.join("shim", "libnvsnap_ibv.so"), IBDIR=os.path.dirname(self.dev), FENCE_FAIL=flag)
        self.refuse_quiesce = lambda: open(flag, "w").close()

    def test_a_quiesce_refused_under_hold_lets_ucx_run_again(self):
        # Review of #4188 (6f913fbe2): a quiesce under "hold" refused after
        # it held UCX work (then: an RDMA file outside UCX; now: NCCL's
        # fence busy) held the launches again, as found, but left UCX work
        # held too: NIXL's transfers waited until the hold ended. UCX ran
        # before; it runs after.
        if FUTEX is None:
            self.skipTest("no futex syscall number for " + os.uname().machine)
        self.start_fence_fail()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.assertEqual(self.ctl("hold"), "ok held")
        self.assertEqual(self.do("Q"), "0 live=1,1,2,1,2,0 uaf=0")  # UCX runs under hold
        self.refuse_quiesce()
        rep = self.ctl("quiesce")
        self.assertEqual(rep, "err busy (NCCL verbs: busy)", rep)
        self.assertEqual(self.ctl("poll").split()[:2], ["ok", "idle"])  # launches still held
        self.assertEqual(self.put_waits(), "0 live=1,1,2,1,2,0 uaf=0", "UCX work stays held after the refusal")

    def test_a_hold_after_a_quiesce_lets_ucx_run(self):
        # Review of #4188 (69e7b4d83): the tool's multi-node rounds send
        # "hold" after a quiesce that passed while another node is busy.
        # "hold" went back to holding launches only, but UCX work stayed
        # held by the quiesce through every later round.
        if FUTEX is None:
            self.skipTest("no futex syscall number for " + os.uname().machine)
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.assertEqual(self.ctl("hold"), "ok held")
        self.assertEqual(self.do("Q"), "0 live=1,1,2,1,2,0 uaf=0")  # UCX runs under hold
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")        # round 1: this node ok
        self.assertEqual(self.ctl("hold"), "ok held")               # round 2 (another node busy)
        self.assertEqual(self.put_waits(), "0 live=1,1,2,1,2,0 uaf=0",
                         "UCX work stays held under 'hold' after a quiesce passed")

    def test_a_quiesce_refused_in_a_later_hold_round_lets_ucx_run(self):
        if FUTEX is None:
            self.skipTest("no futex syscall number for " + os.uname().machine)
        self.start_fence_fail()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.assertEqual(self.ctl("hold"), "ok held")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertEqual(self.ctl("hold"), "ok held")
        self.refuse_quiesce()
        rep = self.ctl("quiesce")
        self.assertEqual(rep, "err busy (NCCL verbs: busy)", rep)
        self.assertEqual(self.put_waits(), "0 live=1,1,2,1,2,0 uaf=0",
                         "UCX work stays held after a refused quiesce in a later hold round")

    def test_a_quiesce_refused_while_ucx_waits_for_its_remap_keeps_it_waiting(self):
        # The same refusal while a rebuild holds UCX work for the peers'
        # maps ("load", no "remap" yet) must not let UCX run before them.
        if FUTEX is None:
            self.skipTest("no futex syscall number for " + os.uname().machine)
        self.start_fence_fail()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.refuse_quiesce()
        rep = self.ctl("quiesce")
        self.assertTrue(rep.startswith("err"), rep)
        self.assertIs(self.put_waits(), True, "UCX ran before its remap")
        self.assertTrue(self.ctl("resume").startswith("ok"))
        th, box = self._held_put
        th.join(30)
        self.assertTrue(box, "the held put never ran")

    def test_revive_logs_nothing_under_the_record_lock(self):
        # Review of #4188: nvsnap_ucx_revive wrote its "stays dead" lines
        # with ux_mu held; a full stderr pipe then blocked every UCX call
        # that takes the lock. They are counted and written after unlock.
        with open(os.path.join(SRC, "nvsnap_ucx.c")) as f:
            body = f.read().split("\nint nvsnap_ucx_revive(", 1)[1].split("\n}\n", 1)[0]
        held = body.split("pthread_mutex_lock(&ux_mu);", 1)[1].rsplit("pthread_mutex_unlock(&ux_mu);", 1)[0]
        self.assertNotIn("ux_ulog(", held)
        self.assertIn("ux_ulog(", body.rsplit("pthread_mutex_unlock(&ux_mu);", 1)[1])

    def test_a_signal_while_ucx_is_held_is_sent_when_it_runs_again(self):
        # Review of #4188: ucp_worker_signal while UCX work is held answered
        # UCS_OK and signalled nothing; a capture that then aborts ("resume"
        # without a release) never sent it: the app's wait never woke.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("E"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertEqual(self.do("W"), "100 live=1,1,1,1,1,0 uaf=0")  # UCS_OK, no wakeup while held
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do(">"), "101 live=1,1,1,1,1,0 uaf=0", "the signal answered UCS_OK was lost")

    def test_a_signal_to_a_worker_this_library_never_saw_is_sent_while_held(self):
        # Review of #4188: a worker of a context made outside this library
        # is not ours to hold, and a signal to it while UCX work is held
        # answered UCS_OK and was kept nowhere: it is sent at once.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("["), "0 live=2,2,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertEqual(self.do("]"), "0 live=2,2,1,1,1,0 uaf=0", "a signal to an untracked worker was lost")
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("]"), "0 live=2,2,1,1,1,0 uaf=0")

    def test_a_failed_exchange_leaves_no_peer_to_revive(self):
        # Review of #4188: a valid row followed by a malformed one (or a
        # read error) failed the remap but left the valid row in the table;
        # a later resume revived an endpoint from that half exchange.
        self.assert_bad_row_rejected(lambda ucx: ucx.split()[0] + " not-hex")

    def test_a_row_with_half_a_hex_pair_is_malformed(self):
        # Review of #4188: "%2x" reads "0g" as 0, so a row whose bytes
        # are half hexadecimal parsed, and the valid rows before it became
        # the table. Every byte pair is two hex digits (either case).
        self.assert_bad_row_rejected(lambda ucx: "ucxa:0g 00")
        self.assert_bad_row_rejected(lambda ucx: ucx.split()[0] + " " + ucx.split()[1][:-2] + "0g")

    def test_upper_case_hex_rows_parse(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
        with open(m) as f:
            rows = [r[:5] + r[5:].upper() if r.startswith("ucx") else r for r in f.read().splitlines()]
        with open(m, "w") as f:
            f.write("\n".join(rows) + "\n")
        rep = self.ctl("remap " + m)
        self.assertTrue(rep.startswith("ok"), rep)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("Q"), "0 live=1,1,1,1,1,0 uaf=0")  # revived from upper-case rows

    def assert_bad_row_rejected(self, bad):
        if getattr(self, "w", None):
            self.w.kill()
            self.w.wait()
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
        with open(m) as f:
            rows = f.read().splitlines()
        with open(m, "w") as f:
            ucx = [r for r in rows if r.startswith("ucxa:")][0]
            f.write("\n".join(rows + [bad(ucx)]) + "\n")
        rep = self.ctl("remap " + m)
        self.assertTrue(rep.startswith("err"), rep)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        rep = self.do("O")  # an endpoint made again to the peer's old address
        self.assertFalse(rep.startswith("0 "), "a row of a failed exchange rebound the address: " + rep)

    def test_ucx_runs_again_only_after_every_remap_step(self):
        # Review of #4188: read_fabmap let UCX work run before the GPU
        # memory, host registrations, imports and NCCL's connections were
        # back; a later step failing left UCX running in a half restored
        # process. Here NCCL's connect (the last step) fails: UCX stays held.
        self.start(extra=os.path.join("shim", "libnvsnap_ibv.so"), IBDIR=os.path.dirname(self.dev), CONNECT_FAIL="1")
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
        self.assertEqual(self.ctl("remap " + m), "err connect refused")
        # A put waits at the gate (no reply) until "resume" lets UCX run:
        # the worker's thread is seen waiting on the gate (a futex), not
        # back reading its next command.
        if FUTEX is None:
            self.skipTest("no futex syscall number for " + os.uname().machine)
        self.w.stdin.write("Q\n")
        self.w.stdin.flush()
        box = []
        th = threading.Thread(target=lambda: box.append(self.w.stdout.readline()), daemon=True)
        th.start()
        deadline = time.monotonic() + 10
        while not blocked_in_futex(self.w.pid) and th.is_alive() and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertTrue(th.is_alive() and blocked_in_futex(self.w.pid), "UCX ran after a failed remap: %r" % box)
        th.join(0.5)
        self.assertTrue(th.is_alive(), "UCX ran after a failed remap: %r" % box)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        th.join(30)
        self.assertEqual(box[0].strip(), "0 live=1,1,1,1,1,0 uaf=0")

    def test_a_peer_missing_from_a_later_exchange_stays_dead(self):
        # Review of #4188: the peers' table was only added to. After a
        # second restore whose exchange leaves a peer out, its endpoint was
        # revived from the first restore's row (here a worker destroyed
        # since: the remap failed). Each exchange is the table alone.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.cycle(rebind=True)
        self.assertEqual(self.do("Q"), "0 live=1,1,1,1,1,0 uaf=0")  # revived to the peer's new address
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        empty = os.path.join(self.tmp, "empty-%d" % self.w.pid)
        open(empty, "w").close()
        rep = self.ctl("remap " + empty)
        self.assertTrue(rep.startswith("ok"), "an earlier exchange's peer was revived: " + rep)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("Q"), "-25 live=1,1,0,1,0,0 uaf=0", "a peer outside this exchange came back")

    def test_a_capture_of_half_a_ucx_is_refused_not_passed(self):
        # Review of #4188: after a failed rebuild UCX stays "released", and
        # quiesce and release answered as if there was nothing to do: a
        # second capture of the process passed over half a UCX.
        self.assert_poisoned_load("7", "live=1,1,0,0,0,0 uaf=0")
        # Launches "hold" held stay held through the refusal (it reopened
        # them): a device-list create waiting at the launch gate stays there.
        self.assertEqual(self.ctl("hold"), "ok held")
        self.assertEqual(self.do("$"), "0 live=1,1,0,0,0,0 uaf=0")
        self.assertIn("the process must be replaced", self.ctl("quiesce"))
        time.sleep(0.5)
        self.assertTrue(self.ctl("poll").startswith("ok idle"), "the refused quiesce let held launches run")
        self.assertEqual(self.do("&"), "0 live=1,1,0,0,0,0 uaf=0")
        rep = self.ctl("release")  # refused (not quiesced), never "ok"
        self.assertTrue(rep.startswith("err"), rep)

    def test_a_remap_on_half_a_ucx_never_tries_to_revive_an_endpoint(self):
        # CodeRabbit on #4188: the poisoned-load tests' only endpoint has no
        # peer address, so revival skipped it either way. Here one made to a
        # peer's address is in the map: the remap refuses before any
        # ucp_ep_create reaches UCX, failed attempts included.
        # The map: this process's own, from a first cycle that revived the
        # endpoint (half a UCX writes none).
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.cycle(rebind=True)
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        shutil.copy(m, m + ".first")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("7"), "0 live=0,0,0,0,0,0 uaf=0")
        self.assertTrue(self.ctl("load").endswith("the process must be replaced"))
        made = self.do("@")
        m += ".first"
        self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
        rep = self.ctl("remap " + m)
        self.assertIn("the process must be replaced", rep)
        self.assertEqual(self.do("@"), made, "remap tried to make an endpoint on half a UCX")

    def test_a_rebuild_whose_memory_map_fails_refuses_every_retry(self):
        # Review of #4188: a retry ran ucp_init into the live context again
        # (a leak), failed with EBADF on the worker whose stand-in the first
        # rebuild closed, and would map memory over the live handle.
        self.assert_poisoned_load("7", "live=1,1,0,0,0,0 uaf=0")

    def test_a_rebuild_whose_rkey_pack_fails_refuses_every_retry(self):
        self.assert_poisoned_load("8", "live=1,1,0,1,0,0 uaf=0")

    def test_a_worker_address_no_malloc_can_hold_fails_the_rebuild_cleanly(self):
        # ux_refresh_blobs copied into malloc's result unchecked: a crash.
        self.assert_poisoned_load("9", "live=1,1,0,1,0,0 uaf=0")
        self.assertIsNone(self.w.poll(), "the process died")

    def test_an_event_fd_number_the_app_reused_refuses_the_release_and_is_left_alone(self):
        # After a rebuild the app's event fd number is a dup of UCX's file.
        # The app closed it and a pipe of its own took the number: the
        # release must not dup2 its stand-in over the pipe.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle()
        self.assertEqual(self.do("b"), "0 live=1,1,0,1,0,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        rep = self.ctl("release")
        self.assertTrue(rep.startswith("err"), rep)
        self.assertEqual(self.do("a"), "0 live=1,1,0,1,0,0 uaf=0", "the app's pipe was replaced")
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_an_event_fd_number_the_app_reused_while_released_fails_the_rebuild(self):
        # The app closed its event fd number while released (the stand-in
        # held it) and a pipe of its own took the number: the rebuild must
        # fail, not dup2 the new worker's file over the pipe.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle()
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("b"), "0 live=0,0,0,0,0,0 uaf=0")
        rep = self.ctl("load")
        self.assertTrue(rep.startswith("err"), rep)
        self.assertEqual(self.do("a"), "0 live=1,1,0,0,0,0 uaf=0", "the app's pipe was replaced")

    def test_close_on_exec_on_the_event_fd_survives_a_rebuild(self):
        # dup2 clears FD_CLOEXEC on the number it writes: a stand-in or the
        # new worker's file at the app's number must keep the flag the app's
        # number had, either way, through the release and the rebuild.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("E"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("o"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("l"), "1 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("l"), "1 live=0,0,0,0,0,0 uaf=0", "while released")
        self.assertTrue(self.ctl("load").startswith("ok"))
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
        self.assertTrue(self.ctl("remap " + m).startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("l"), "1 live=1,1,0,1,0,0 uaf=0", "after the rebuild")
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0")
        # The other way round, through a second cycle (the event fd is now a
        # dup of UCX's: the stand-in goes in at once).
        self.assertEqual(self.do("?"), "0 live=1,1,0,1,0,0 uaf=0")
        self.assertEqual(self.do("l"), "0 live=1,1,0,1,0,0 uaf=0")
        self.cycle()
        self.assertEqual(self.do("l"), "0 live=1,1,0,1,0,0 uaf=0", "after a second rebuild")
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0")

    def test_a_quiesce_that_goes_no_further_leaves_ucx_as_it_was(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")  # UCX's RDMA file is left out of its check
        self.assertEqual(self.rdma_open(), 1)
        self.assertEqual(self.do("s"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")  # the same endpoint still works

    def test_rebind_maps_cached_address_and_rkey(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle(rebind=True)
        self.assertEqual(self.do("O"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_rebind_revives_an_endpoint_made_to_a_peer_address(self):
        # An engine that never dials again (vLLM's NIXL connector) keeps
        # using the endpoint and rkey it had: made again under its values.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.cycle(rebind=True)
        self.assertEqual(self.do("Q"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("p"), "-25 live=1,1,1,1,1,0 uaf=0")  # made without an address: stays dead

    def test_an_endpoint_the_rebind_cannot_make_again_fails_the_remap(self):
        # The peer sent its map, but UCX cannot make the endpoint again: the
        # remap must say so, not report success with the app's handle dead.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
        self.assertEqual(self.do("X"), "0 live=1,1,0,1,0,0 uaf=0")
        rep = self.ctl("remap " + m)
        self.assertTrue(rep.startswith("err UCX endpoint to a rebound peer could not be made again"), rep)
        # A retry makes it again, and the app's handles work.
        self.assertTrue(self.ctl("remap " + m).startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("Q"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_without_rebind_an_endpoint_to_a_peer_stays_dead(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("O"), "0 live=1,1,2,1,2,0 uaf=0")
        self.cycle(rebind=False)
        self.assertEqual(self.do("Q"), "-25 live=1,1,0,1,0,0 uaf=0")

    def test_without_rebind_cached_metadata_is_stale(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle(rebind=False)
        self.assertEqual(self.do("O"), "-6 live=1,1,0,1,0,0 uaf=0")  # UCS_ERR_UNREACHABLE

    def test_a_request_not_freed_is_busy(self):
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("h"), "0 live=1,1,1,1,1,1 uaf=0")
        rep = self.ctl("quiesce")
        self.assertTrue(rep.startswith("err busy (UCX: 0 call(s) in progress, 1 request(s) not freed"), rep)
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,1 uaf=0")  # nothing destroyed; work goes on
        self.assertEqual(self.do("f"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle()

    def test_a_callback_sending_from_the_quiesce_drain_does_not_block_it(self):
        # The drain progresses the worker on the control thread with UCX work
        # held; the completion callback it runs sends again. That send must
        # not wait for the gate the same thread holds closed.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("R"), "0 live=1,1,1,1,1,1 uaf=0")  # a request outstanding
        try:
            rep = self.ctl("quiesce", timeout=10)
        except socket.timeout:
            self.fail("quiesce hung: the callback's send waited on the gate the draining control thread holds")
        self.assertEqual(rep, "ok quiesced")
        self.assertEqual(self.do("k"), "100 live=1,1,1,1,1,0 uaf=0")  # one callback, its put went through
        self.cycle()  # the release and rebuild go on from that quiesce

    def test_an_epoll_set_added_by_the_raw_syscall_wakes_after_a_rebuild(self):
        # Go's runtime calls epoll_ctl as a system call, not through libc:
        # no hook sees it. The set must still watch the rebuilt worker.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("S"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("W"), "0 live=1,1,1,1,1,0 uaf=0")  # wakes before the release
        self.cycle()
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0", "the raw-syscall epoll set missed the rebuilt worker's signal")
        self.cycle()
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0", "after a second rebuild")

    def test_an_epoll_set_added_while_released_wakes_after_the_rebuild(self):
        # The app adds the event fd (the stand-in, then) to its epoll set
        # between the release and the rebuild, by the raw system call.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("S"), "0 live=0,0,0,0,0,0 uaf=0")
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("W"), "0 live=1,1,0,1,0,0 uaf=0", "an epoll entry made while released was lost")

    def test_memory_a_callback_allocates_during_the_drain_refuses(self):
        # The refusal checks ran before the drain; the drain runs the app's
        # completion callback, which maps 4 KiB UCX allocates. A release
        # would unmap it with nothing to preserve its contents: refuse.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("M"), "0 live=1,1,1,1,1,1 uaf=0")  # a request outstanding
        rep = self.ctl("quiesce")
        self.assertEqual(self.do("m"), "0 live=1,1,1,2,1,0 uaf=0")  # the callback ran and mapped it
        self.assertTrue(rep.startswith("err UCX cannot be released: UCX memory was mapped with ALLOCATE"), rep)
        self.assertTrue(self.ctl("release").startswith("err"))      # nothing destroyed
        self.assertEqual(self.do("p"), "0 live=1,1,1,2,1,0 uaf=0")  # the app runs on

    def test_a_worker_destroyed_while_the_drain_looks_it_up_is_not_progressed(self):
        # Another thread, already inside UCX when the gate closes, destroys
        # the worker just after the drain read it from the records. The
        # drain must not then progress the freed worker.
        self.start(worker="worker-race")
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("c"), "0 live=1,1,0,1,0,0 uaf=0")  # no endpoint on it
        self.assertEqual(self.do("D"), "0 live=1,1,0,1,0,0 uaf=0")  # the destroy waits, inside UCX
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.do("F")
        self.assertEqual(self.do("s"), "0 live=1,0,0,1,0,0 uaf=0", "the drain progressed a destroyed worker")
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_callback_the_release_forced_close_runs_may_call_ucx(self):
        # The release force-closes an endpoint with a send still pending in
        # the app's own request storage (not counted as outstanding). UCX
        # cancels the send from the progress that completes the close, and
        # its callback takes the engine's error path: it closes the
        # endpoint. That call must not wait for the gate the release thread
        # holds closed (the release would hang), nor reach UCX for an
        # endpoint already being closed; new memory it maps is refused.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("P"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        try:
            rep = self.ctl("release", timeout=10)
        except socket.timeout:
            self.fail("release hung: the callback its forced close ran waited on the gate")
        self.assertTrue(rep.startswith("ok"), rep)
        self.assertEqual(self.do("q"), "1 live=0,0,0,0,0,0 uaf=0")     # the callback ran once, nothing left
        self.assertEqual(self.do("u"), "-16 live=0,0,0,0,0,0 uaf=0")   # cancelled
        self.assertEqual(self.do("v"), "0 live=0,0,0,0,0,0 uaf=0")     # its close succeeded, not reaching UCX twice
        self.assertEqual(self.do("V"), "-16 live=0,0,0,0,0,0 uaf=0")   # no new memory while released
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("s"), "0 live=1,1,0,1,0,0 uaf=0")

    def test_a_release_without_fds_for_every_stand_in_changes_nothing(self):
        # Review of #4188: four workers, two fd slots free. The release
        # ignored eventfd's failure and destroyed every worker; no load
        # could make them again, even once fds were freed.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        for n in (2, 3, 4):
            self.assertEqual(self.do("w"), "0 live=1,%d,1,1,1,0 uaf=0" % n)
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertEqual(self.do("H"), "0 live=1,4,1,1,1,0 uaf=0")
        rep = self.ctl("release")
        self.assertEqual(self.do("s"), "0 live=1,4,1,1,1,0 uaf=0", "the refused release destroyed UCX objects: " + rep)
        self.assertTrue(rep.startswith("err UCX cannot be released: no stand-in eventfd"), rep)
        self.assertEqual(self.do("I"), "0 live=1,4,1,1,1,0 uaf=0")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("s"), "0 live=0,0,0,0,0,0 uaf=0")
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("s"), "0 live=1,4,0,1,0,0 uaf=0")

    def test_a_device_list_create_waiting_across_a_rebuild_is_refused(self):
        # Review of #4188: a create that read generation 0, waited at the
        # gate through a release and a rebuild, then passed its original
        # parameters (old handles) to the new UCX.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertEqual(self.do("$"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("^"), "-22 live=1,1,0,1,0,0 uaf=0", "a create from before the rebuild ran on it")
        self.assertEqual(self.do("&"), "0 live=1,1,0,1,0,0 uaf=0", "a create from before the rebuild reached UCX")

    def test_a_device_list_create_after_a_rebuild_fails_and_lets_quiesce_pass(self):
        # A create after a rebuild fails (UNSUPPORTED, -22): its parameters
        # may hold handles from before. It reaches no UCX and counts as
        # nothing made since the rebuild, so the next capture goes ahead.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle(rebind=False)
        self.assertEqual(self.do("$"), "0 live=1,1,0,1,0,0 uaf=0")
        self.assertEqual(self.do("^"), "-22 live=1,1,0,1,0,0 uaf=0", "a create after the rebuild ran")
        self.assertEqual(self.do("&"), "0 live=1,1,0,1,0,0 uaf=0", "a create after the rebuild reached UCX")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_release_ucx_refused_untouched_keeps_the_lease(self):
        # Review of #4188: a UCX refusal before anything is destroyed ended
        # the lease, so a tool that exited before "resume" left launches
        # held for good. The lease stands, and the tool's exit opens them.
        log = open(os.path.join(self.tmp, "lease.log"), "w+")
        self.addCleanup(log.close)
        self.start(stderr=log)
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        for n in (2, 3, 4):
            self.assertEqual(self.do("w"), "0 live=1,%d,1,1,1,0 uaf=0" % n)
        tool = (
            "import socket, sys\n"
            "def ctl(c):\n"
            "    s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)\n"
            "    s.settimeout(30)\n"
            "    s.connect('\\0nvsnap-gpushare.%d' % int(sys.argv[1]))\n"
            "    s.send(c.encode() + b'\\0')\n"
            "    r = s.recv(4096).rstrip(b'\\0').decode()\n"
            "    s.close()\n"
            "    return r\n"
            "for line in sys.stdin:\n"
            "    print(ctl(line.strip()), flush=True)\n")
        p = subprocess.Popen([sys.executable, "-I", "-c", tool, str(self.w.pid)], stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)

        def send(c):
            p.stdin.write(c + "\n")
            p.stdin.flush()
            return p.stdout.readline().strip()

        self.assertEqual(send("hold"), "ok held")
        self.assertEqual(send("quiesce"), "ok quiesced")
        self.assertEqual(self.do("H"), "0 live=1,4,1,1,1,0 uaf=0")
        rep = send("release")
        p.stdin.close()
        p.wait(timeout=30)
        p.stdout.close()
        self.assertTrue(rep.startswith("err UCX cannot be released: no stand-in eventfd"), rep)
        reopened = False
        for _ in range(300):
            log.seek(0)
            if "launches run again" in log.read():
                reopened = True
                break
            time.sleep(0.01)
        self.assertTrue(reopened, "a UCX release refused before it changed anything ended the lease")
        self.assertEqual(self.do("I"), "0 live=1,4,1,1,1,0 uaf=0")
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_request_cancel_across_a_release_does_not_reach_ucx(self):
        # A cancel while released names a request destroyed with its
        # worker: it waits for the gate like other calls, and then does
        # nothing (the request is gone; its worker is a new one).
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("x"), "0 live=0,0,0,0,0,0 uaf=0")
        time.sleep(0.2)  # the cancel is called, and waits for the gate, before the rebuild
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("y"), "0 live=1,1,0,1,0,0 uaf=0", "a cancel reached UCX on a released worker")

    def test_a_request_cancel_while_quiesced_runs_after_resume(self):
        # Held, not dropped: with no release in between, the request still
        # exists, and the cancel reaches UCX once UCX work runs again.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertEqual(self.do("x"), "0 live=1,1,1,1,1,0 uaf=0")
        time.sleep(0.3)
        self.assertEqual(self.do("z"), "0 live=1,1,1,1,1,0 uaf=0", "a cancel reached UCX with UCX work held")
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("y"), "1 live=1,1,1,1,1,0 uaf=0")

    def test_request_calls_while_released_do_not_reach_ucx(self):
        # ucp_request_check_status and ucp_request_free do not wait for the
        # gate (the drain needs the app to free requests while UCX work is
        # held), but while released every UCX request is gone: a status
        # check says cancelled, a free does nothing, neither reaches UCX.
        self.start()
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertEqual(self.do("T"), "-16 live=0,0,0,0,0,0 uaf=0", "a status check reached UCX while released")
        self.assertEqual(self.do("G"), "0 live=0,0,0,0,0,0 uaf=0", "a request free reached UCX while released")
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")  # the count of requests the app holds is intact
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_every_intercepted_ucx_call_goes_through_the_gate(self):
        # The library's interception table: every ucp_/uct_/ucs_ symbol it
        # exports. Each must enter the gate (ux_enter, ux_enter_nowait, or
        # the GPU-device API's ucx_dev_enter), or be listed below with why
        # a release cannot touch what it takes. And each UCX call the
        # library declares handled (UCP_FNS) must be exported, or be listed
        # as passed through. A new wrapper without a gate fails here.
        ungated = {
            "ucp_config_read": "a config is not a UCX object the release destroys",
            "ucp_config_modify": "a config is not a UCX object the release destroys",
            "ucp_config_release": "a config is not a UCX object the release destroys",
            "ucp_device_mem_list_release": "a live list refuses quiesce: no release while one exists",
            "ucs_netlink_route_exists": "a kernel route query: no UCX object",
            "ucs_netlink_is_best_route": "a kernel route query: no UCX object",
            "ucs_netlink_get_local_route_ndev_index": "a kernel route query: no UCX object",
            "ucs_netlink_route_matches": "a kernel route query: no UCX object",
            "ucs_netlink_foreach_route": "a kernel route walk: no UCX object",
        }
        passed_through = {"ucp_rkey_buffer_release": "frees the app's packed-rkey bytes: no UCX object"}
        # ucx_dev_create: the device-list creates' common body (the export
        # and each copy's dlsym slot), which enters ucx_dev_enter; checked
        # below.
        gates = ("ux_enter(", "ux_enter_nowait(", "ucx_dev_enter(", "ucx_dev_create(")
        lib = os.path.join(self.tmp, "libnvsnap_gpushare.so")
        out = subprocess.run(["nm", "-D", "--defined-only", lib], check=True, capture_output=True, text=True).stdout
        exported = sorted({ln.split()[-1] for ln in out.splitlines()
                           if ln.split() and ln.split()[-1].startswith(("ucp_", "uct_", "ucs_"))})
        self.assertIn("ucp_put_nbx", exported)
        src = ""
        for f in ("nvsnap_ucx.c", "gpushare.c"):
            with open(os.path.join(SRC, f)) as fh:
                src += fh.read() + "\n"

        def body(name):
            m = re.search(r"^(?:API |int8_t |int |void |unsigned |ucs_status_t |ucs_status_ptr_t )[^;{]*\b%s\(" % name,
                          src, re.M)
            if not m:  # made by a macro (UCX_DEV_CREATE(name)): the macro's body
                mm = re.search(r"^(\w+)\(%s\)$" % name, src, re.M)
                self.assertIsNotNone(mm, "%s is exported but not defined in the library's source" % name)
                m = re.search(r"^#define %s\(" % mm.group(1), src, re.M)
                end = src.index("\n\n", m.start())
                return src[m.start():end]
            i = src.index("{", m.end())
            depth = 0
            for j in range(i, len(src)):
                depth += {"{": 1, "}": -1}.get(src[j], 0)
                if depth == 0:
                    return src[i:j + 1]
            self.fail("unbalanced braces after " + name)

        bad = []
        m = re.search(r"^static int8_t ucx_dev_create\(", src, re.M)
        self.assertIsNotNone(m, "ucx_dev_create is gone: list its replacement's gate")
        create = src[m.start():src.index("\n}\n", m.start())]
        self.assertIn("ucx_dev_enter(", create, "ucx_dev_create does not enter the gate")
        for name in exported:
            gated = any(g in body(name) for g in gates)
            if name in ungated:
                if gated:
                    bad.append("%s is listed as ungated but enters the gate: take it off the list" % name)
            elif not gated:
                bad.append("%s is intercepted but does not go through the gate" % name)
        for name in ungated:
            if name not in exported:
                bad.append("%s is listed as ungated but not exported: take it off the list" % name)
        fns = re.search(r"#define UCP_FNS\(X\)(.*?)\n\n", src, re.S).group(1)
        for n in re.findall(r"X\([^,]+,\s*(\w+),", fns):
            name = "ucp_" + n
            if name not in exported and name not in passed_through:
                bad.append("%s is handled (UCP_FNS) but not intercepted: it reaches UCX with no gate" % name)
        self.assertEqual(bad, [])

    def test_allocated_memory_refuses(self):
        self.start()
        self.assertEqual(self.do("A"), "0 live=1,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        self.assertTrue(rep.startswith("err UCX cannot be released: UCX memory was mapped with ALLOCATE"), rep)
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_an_unhandled_call_refuses(self):
        self.start("plugin-tag.so")
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        self.assertIn("plugin-tag.so calls ucp_tag_send_nbx, which this library does not handle", rep)
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")

    def released_and_rebuilt_as_made(self, how, extra=None):
        """Context made as `how` makes it: released, made again from the same
        parameters and config, and a put and a get work across the rebuild."""
        self.start(extra=extra)
        self.assertEqual(self.do(how), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("#"), "1 live=1,1,1,1,1,0 uaf=0")
        self.cycle()
        self.assertEqual(self.do("#"), "2 live=1,1,0,1,0,0 uaf=0")  # made again, once
        self.assertEqual(self.do("="), "0 live=1,1,0,1,0,0 uaf=0", "the rebuild's ucp_init differs (stderr)")
        self.assertEqual(self.do("O"), "0 live=1,1,1,1,1,0 uaf=0")  # reconnect from cached metadata, put
        self.assertEqual(self.do("Q"), "0 live=1,1,1,1,1,0 uaf=0")  # put
        self.assertEqual(self.do("g"), "0 live=1,1,1,1,1,0 uaf=0")  # get
        self.cycle()  # a second round, from the record the first rebuild kept
        self.assertEqual(self.do("#"), "3 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("="), "0 live=1,1,1,1,1,0 uaf=0", "after a second rebuild")
        # The endpoint made to the peer's address was made again under its value.
        self.assertEqual(self.do("Q"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("g"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_a_long_packed_rkey_is_made_again_at_the_remap(self):
        # UCX packs an rkey with a key per memory domain: with several NICs
        # it is longer than 256 bytes (320 here). An rkey unpacked from it
        # before the release is unpacked again from the peer's new key.
        self.start()
        self.assertEqual(self.do("5"), "0 live=0,0,0,0,0,0 uaf=0")
        self.assertEqual(self.do("1"), "0 live=1,1,1,1,1,0 uaf=0")
        self.cycle()
        self.assertEqual(self.do("O"), "0 live=1,1,1,1,1,0 uaf=0")  # endpoint and 320-byte rkey from cached metadata
        self.cycle()
        self.assertEqual(self.do("Q"), "0 live=1,1,1,1,1,0 uaf=0", "the 320-byte rkey was not made again")
        self.assertEqual(self.do("g"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_a_context_made_as_nixl_makes_it_is_released_and_rebuilt(self):
        self.released_and_rebuilt_as_made("1")

    def test_a_context_made_as_open_mpi_makes_it_is_released_and_rebuilt(self):
        # Open MPI 5's pml/ucx sets node_local_id (UCX 1.22's field_mask bit
        # 9), which UCX headers before it do not define: it is kept and given
        # again at its place after name.
        self.released_and_rebuilt_as_made("2")

    def test_an_importer_that_holds_no_ucx_handle_does_not_refuse(self):
        # As HPC-X's libopen-pal under pml=ob1: it imports calls the library
        # does not handle but never made a context or was handed a handle.
        # NIXL's context is released and rebuilt, and works after.
        self.released_and_rebuilt_as_made("1", extra="libopal-x.so")

    def test_an_importer_that_made_a_context_refuses(self):
        self.start(extra="libopal-x.so")
        self.assertEqual(self.do("1"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("B"), "0 live=2,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        self.assertRegex(rep, r"^err UCX cannot be released: \S*/libopal-x\.so calls ucp_\w+, which this library "
                              r"does not handle", rep)
        self.assertEqual(self.rdma_open(), 2)  # nothing destroyed, and it runs on
        self.assertEqual(self.do("p"), "0 live=2,1,1,1,1,0 uaf=0")

    def test_an_importer_handed_a_worker_that_it_uses_refuses(self):
        # The plugin made the worker; another library, outside the plugin's
        # needed closure, is handed it and calls UCX with it.
        self.start(extra="libopal-x.so")
        self.assertEqual(self.do("1"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")  # not yet: it holds nothing
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("U"), "0 live=1,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        self.assertRegex(rep, r"^err UCX cannot be released: \S*/libopal-x\.so calls ucp_\w+, which this library "
                              r"does not handle", rep)
        self.assertEqual(self.rdma_open(), 1)
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_an_importer_whose_ucx_call_is_a_tail_call_refuses(self):
        # opal_progress ends in a jump to ucp_worker_progress (optimized), so
        # the call's return address is in its caller (the worker program),
        # not in libopal. The library must still count libopal as holding
        # the worker: it can then call ucp_worker_fence, which goes straight
        # to UCX, on a worker the release destroyed.
        objdump = shutil.which("objdump")
        if objdump:
            dis = subprocess.run([objdump, "-d", "--no-show-raw-insn", os.path.join(self.tmp, "libopal-x.so")],
                                 capture_output=True, text=True, check=True).stdout
            body = dis.split("<opal_progress>:", 1)[1].split("\n\n", 1)[0]
            self.assertRegex(body, r"jmp\s+\S+\s+<ucp_worker_progress@plt>", "the fixture's progress is not a tail call")
            self.assertNotIn("call", body)
        self.start(extra="libopal-x.so")
        self.assertEqual(self.do("1"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("K"), "0 live=1,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        if rep.startswith("ok"):
            rel = self.ctl("release")
            self.fail("quiesce let the release go on (%s; %s); libopal's fence then: %s" % (rep, rel, self.do("L")))
        self.assertRegex(rep, r"^err UCX cannot be released: \S*/libopal-x\.so calls ucp_\w+, which this library "
                              r"does not handle", rep)
        self.assertEqual(self.rdma_open(), 1)
        self.assertEqual(self.do("L"), "0 live=1,1,1,1,1,0 uaf=0")  # its fence reaches a live worker

    def test_a_tail_call_inside_the_plugin_does_not_refuse(self):
        # NIXL's worker wrapper may end in a jump to ucp_worker_progress: the
        # return address is then the plugin's own caller, in the plugin. That
        # names the plugin alone, not every object importing the call (here
        # libopal, which holds nothing).
        self.start(extra="libopal-x.so")
        self.assertEqual(self.do("1"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("6"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_an_importer_in_the_makers_needed_closure_refuses(self):
        # plugin-mid.so needs libmid-x.so, which needs libopal-x.so: the
        # plugin can hand its handles to it without calling through the library.
        self.start("plugin-mid.so")
        self.assertEqual(self.do("1"), "0 live=1,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        self.assertRegex(rep, r"^err UCX cannot be released: \S*/libopal-x\.so calls ucp_\w+, which this library "
                              r"does not handle", rep)
        self.assertEqual(self.rdma_open(), 1)
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")

    def test_a_context_with_a_field_this_library_does_not_know_refuses(self):
        self.start()
        self.assertEqual(self.do("3"), "0 live=1,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        self.assertEqual(rep, "err UCX cannot be released: a UCX context made by plugin.so set ucp_params_t "
                              "field_mask bits 0x400, which this library cannot give UCX again", rep)
        self.assertEqual(self.rdma_open(), 1)  # nothing destroyed, and it runs on
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")
        self.assertEqual(self.do("#"), "1 live=1,1,1,1,1,0 uaf=0")

    def test_a_context_from_a_config_this_library_did_not_see_read_refuses(self):
        self.start()
        self.assertEqual(self.do("4"), "0 live=1,1,1,1,1,0 uaf=0")
        rep = self.ctl("quiesce")
        self.assertEqual(rep, "err UCX cannot be released: a UCX context made by plugin.so was given a config "
                              "this library did not see read, so it cannot read it again", rep)
        self.assertEqual(self.rdma_open(), 1)
        self.assertEqual(self.do("p"), "0 live=1,1,1,1,1,0 uaf=0")

    # External review 2026-12-13 pm: "release" answered ok while procfs
    # showed what CRIU cannot dump. Its last step is one procfs fence for
    # every rank (NCCL, UCX-only, both): every file under the RDMA device
    # directory and every mapping of one, nothing left out. Which files are
    # UCX's is never told by when they were opened. (NCCL-only ranks:
    # test_rdma_nccl.py, test_fence_*.)

    def start_rank(self, kind, **env):
        """kind: "ucx" (NIXL's UCX only) or "nccl+ucx" (NCCL's verbs too)."""
        extra = os.path.join("shim", "libnvsnap_ibv.so") if "nccl" in kind else None
        self.start(extra=extra, IBDIR=os.path.dirname(self.dev), PLAIN=self.plain, **env)
        self.assertEqual(self.do("i"), "0 live=1,1,1,1,1,0 uaf=0")

    def refused_and_left(self, kind, left, late=None):
        """A capture of a rank holding the app's own RDMA (late: made by
        this plugin command between "quiesce" and "release"). "quiesce" may
        refuse it (only before anything stops), else "release" must; either
        way the app's RDMA (left: files, mappings) is still there, and a
        rank without NCCL runs on after the tool's rollback."""
        q = self.ctl("quiesce")
        if late:
            self.assertEqual(q, "ok quiesced")
            self.assertTrue(self.do(late).startswith("0 "), late)
        if q.startswith("ok"):
            rep = self.release_checked()
            self.assertRegex(rep, r"^err %d RDMA device file\(s\) open, %d mapped" % left, rep)
            self.assertEqual(self.blockers(), left, "the app's RDMA was touched")
            if "nccl" in kind:  # NCCL's verbs are released: never runs again
                self.assertIn("cannot run again", rep)
                self.assertIn("cannot run again", self.ctl("resume"))
                return
            self.assertTrue(self.ctl("load").startswith("ok"))
            self.assertTrue(self.ctl("remap").startswith("ok"))
        else:
            self.assertRegex(q, r"^err \d+ RDMA device file\(s\) open", q)
        self.assertTrue(self.ctl("resume").startswith("ok"))
        n, m = self.blockers()  # the app's RDMA (beside UCX's and NCCL's, open again)
        self.assertTrue(n >= left[0] and m >= left[1], (n, m, left))
        self.assertRegex(self.do("s"), r"^0 live=1,1,\d,1,\d,0 uaf=0$")

    def probe_init_open(self, kind):
        # An app thread opens an RDMA file while UCX's init opens its own.
        self.start_rank(kind, INIT_FOREIGN=self.dev)
        self.refused_and_left(kind, (1, 0))

    def probe_residual_map(self, kind, late):
        # A mapping of the device whose file was closed: before "quiesce",
        # or between it and "release".
        self.start_rank(kind)
        if not late:
            self.assertTrue(self.do("*").startswith("0 "))
        self.refused_and_left(kind, (0, 1), late="*" if late else None)

    def probe_late_open(self, kind):
        self.start_rank(kind)
        self.refused_and_left(kind, (1, 0), late="|")

    def probe_plain_files(self, kind):
        # Regular files, opened during UCX's init, before "quiesce" and
        # between it and "release": nothing CRIU refuses; the capture goes
        # through, and procfs shows no RDMA after it.
        self.start_rank(kind, INIT_FOREIGN=self.plain)
        self.assertTrue(self.do("+").startswith("0 "))
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.do("+").startswith("0 "))
        rep = self.release_checked()
        self.assertTrue(rep.startswith("ok"), rep)
        self.assertTrue(self.ctl("load").startswith("ok"))
        self.assertTrue(self.ctl("remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def probe_pause_then_fence(self, kind):
        # An mx pause (no Python here: "ok no Python", then the RDMA count)
        # with UCX contexts held passes: UCX's file cannot be told from the
        # app's, so the count refuses nothing. The app's file is then
        # refused by release's fence.
        self.start_rank(kind)
        self.assertTrue(self.do("|").startswith("0 "))  # the app's RDMA file, beside UCX's
        rep = self.ctl("mx pause")
        self.assertEqual(rep, "ok no Python; 2 RDMA device file(s) open, 0 mapped, with UCX contexts held "
                              "(release's fence decides)", rep)
        self.refused_and_left(kind, (1, 0))

    def test_fence_ucx_only_a_pause_with_ucx_held_passes_and_the_fence_refuses(self):
        self.probe_pause_then_fence("ucx")

    def test_fence_nccl_ucx_a_pause_with_ucx_held_passes_and_the_fence_refuses(self):
        self.probe_pause_then_fence("nccl+ucx")

    def test_fence_without_ucx_contexts_a_pause_refuses_the_apps_rdma(self):
        # The same file with no UCX context: nothing to wait for, the pause
        # refuses it (the skip is only for held UCX contexts).
        self.start()
        self.assertEqual(self.do(","), "0 live=0,0,0,0,0,0 uaf=0")  # UCX was used (the control socket is up)
        self.assertTrue(self.do("|").startswith("0 "))
        rep = self.ctl("mx pause")
        self.assertEqual(rep, "err 1 RDMA device file(s) still open, 0 mapped (no Python): CRIU cannot dump them", rep)

    def test_fence_ucx_only_a_file_opened_during_ucx_init_refuses(self):
        self.probe_init_open("ucx")

    def test_fence_ucx_only_a_residual_mapping_refuses(self):
        self.probe_residual_map("ucx", late=False)

    def test_fence_ucx_only_a_residual_mapping_made_after_quiesce_refuses(self):
        self.probe_residual_map("ucx", late=True)

    def test_fence_ucx_only_a_late_open_refuses(self):
        self.probe_late_open("ucx")

    def test_fence_ucx_only_regular_files_do_not_refuse(self):
        self.probe_plain_files("ucx")






    def test_fence_nccl_ucx_a_file_opened_during_ucx_init_refuses(self):
        self.probe_init_open("nccl+ucx")

    def test_fence_nccl_ucx_a_residual_mapping_refuses(self):
        self.probe_residual_map("nccl+ucx", late=False)

    def test_fence_nccl_ucx_a_residual_mapping_made_after_quiesce_refuses(self):
        self.probe_residual_map("nccl+ucx", late=True)

    def test_fence_nccl_ucx_a_late_open_refuses(self):
        self.probe_late_open("nccl+ucx")

    def test_fence_nccl_ucx_regular_files_do_not_refuse(self):
        self.probe_plain_files("nccl+ucx")


if __name__ == "__main__":
    unittest.main()
