#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""libnvsnap_ibv: NCCL's verbs, destroyed before a checkpoint and created
again after it, on other NICs.

No NIC: a fake libibverbs moves bytes between the queue pairs of one
process, and checks every queue pair number, GID, LID and key it is given
against the live objects. fake_move() makes it another node: a new GID and
LID, and new numbers for every queue pair and registration. A program that
uses verbs as NCCL does (dlopen, dlvsym, the shadow context's ops) writes
with immediate data from one queue pair to the other, then the test

  * suspends: every device is closed, and a completion NCCL had not polled
    yet, and a receive it had posted, survive;
  * moves to the "other node", restores, exchanges the new numbers through
    a fabmap-style file and reconnects;
  * writes again with the numbers and keys NCCL had from before: the bytes
    land, the receive posted before the suspend completes, and the
    completion names NCCL's queue pair number.

A second program (ROLLBACK) runs under libnvsnap_gpushare with the same
library, and nvsnap-gpu-suspend suspends it: the release cannot destroy
one queue pair, and the tool's own rollback (undo, remap_all) must leave
that queue pair reaching its re-created peer. TOOL_SRC names another
nvsnap-gpu-suspend.c to build instead (negative controls).

Run: python3 -I tests/gpushare/host/test_ibv.py
(IBV_INC names the directory with infiniband/verbs.h; default /usr/include.
CUDA_INC names the one with cuda.h; default /usr/local/cuda/include.)
"""

import errno
import os
import re
import selectors
import shutil
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
IBV_INC = os.environ.get("IBV_INC", "/usr/include")
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")
sys.path.insert(0, HERE)


def cuda_version():
    """CUDA_VERSION of the cuda.h the tool is built with (0 if unknown)."""
    try:
        with open(os.path.join(CUDA_INC, "cuda.h")) as f:
            for line in f:
                if line.startswith("#define CUDA_VERSION "):
                    return int(line.split()[2])
    except (OSError, ValueError, IndexError):
        pass
    return 0


from test_rdma_nccl import STUB as CUDA_STUB  # noqa: E402  (libcuda for gpushare's quiesce)
from test_sync_open import STUB as CKPT_STUB  # noqa: E402  (checkpoint states)

# The tool checkpoints through the libcuda the worker maps, so the worker's
# stub carries CKPT_STUB's checkpoint API in place of its own no-ops (cuInit
# and cuGetErrorName stay CUDA_STUB's).
CUDA_STUB = "\n".join(l for l in CUDA_STUB.splitlines()
                      if not l.startswith(("STUB_FN(cuCheckpointProcess", "CUresult cuDeviceGetCount")))
# The process's GPUs, by PCI bus id (the ibv library reads their sysfs path
# for the PCIe topology): one by default; fake_gpus("a,b") changes them.
GPU_STUB = r"""
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static char gpu_list[256];
void fake_gpus(const char *l) { snprintf(gpu_list, sizeof(gpu_list), "%s", l); }
static const char *gpus(void)
{
    const char *e = getenv("FAKE_GPUS");  /* this process's, from the start */
    return gpu_list[0] ? gpu_list : e && *e ? e : "0000:1B:00.0";
}
int cuDeviceGetCount(int *n) { const char *s = gpus(); *n = 1; for (; *s; s++) *n += *s == ','; return 0; }
/* A GPU's UUID: its ordinal, as the driver reports the captured GPUs' in a
 * restored process (the bus IDs may say otherwise). */
int cuDeviceGetUuid_v2(unsigned char *u, int d)
{
    const char *e = getenv("FAKE_UUID");  /* other GPUs than another process's */
    const char *b = getenv("FAKE_UUID_BASE");  /* ordinal 0's last byte: GPUs shifted against another process's */
    memset(u, 0, 16);
    u[0] = 0xa0, u[1] = (unsigned char)(e ? atoi(e) : 0), u[15] = (unsigned char)(d + (b ? atoi(b) : 0));
    return 0;
}
int cuDeviceGet(int *d, int o) { *d = o; return 0; }
int cuDeviceGetPCIBusId(char *b, int len, int d)
{
    const char *s = gpus();
    for (; d > 0 && s; d--) if ((s = strchr(s, ','))) s++;
    if (!s) return 101;
    snprintf(b, (size_t)len, "%.*s", (int)strcspn(s, ","), s);
    return 0;
}
"""
CKPT_STUB = "\n".join(l for l in CKPT_STUB.splitlines()
                      if not l.startswith(("CUresult cuInit", "CUresult cuGetErrorName")))
# LATE_SIG (the tool's env): the driver lock, which the tool takes after
# "release" answered and before it freezes the process, has the worker open
# a late RDMA file first (SIGUSR1; ROLLBACK's LATE_PATH), as a library
# opening a device lazily would (R2, P2-1 of the #4188 review).
_LOCK = "CUresult cuCheckpointProcessLock(int pid, void *a)\n{\n    (void)pid; (void)a;\n"
assert CKPT_STUB.count(_LOCK) == 1
CKPT_STUB = CKPT_STUB.replace(_LOCK, r"""
#include <poll.h>
#include <signal.h>
#include <stdlib.h>
#include <unistd.h>
""" + _LOCK + r"""
    const char *ack = getenv("LATE_SIG");
    if (ack) {
        struct pollfd p = { .fd = atoi(ack), .events = POLLIN };
        char byte;
        if (kill(pid, SIGUSR1) || poll(&p, 1, 5000) != 1 || !(p.revents & POLLIN) ||
            read(p.fd, &byte, 1) != 1 || byte != '1') return 1;
    }
""")

FAKE = r"""
#include <endian.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/timerfd.h>
#include <time.h>
#include <unistd.h>

/* Two devices that number their keys and queue pairs alike, as NICs do. */
static int epoch, counter[2], open_ctxs;
static struct ibv_device dev0 = { .node_type = IBV_NODE_CA, .transport_type = IBV_TRANSPORT_IB, .name = "fake0" };
static struct ibv_device dev1 = { .node_type = IBV_NODE_CA, .transport_type = IBV_TRANSPORT_IB, .name = "fake1" };
static struct ibv_device *devs[3] = { &dev0, &dev1, NULL };
static int di(struct ibv_context *c) { return c->device == &dev1; }

struct fmr { struct ibv_mr m; int live; };
struct fwc { struct ibv_wc w; };
struct fcq { struct ibv_cq c; struct ibv_wc q[256]; int n; int live; };
struct frecv { uint64_t wr_id; struct ibv_sge sg; };
struct fqp { struct ibv_qp q; uint32_t dest; union ibv_gid dgid; uint16_t dlid; int global; int sgid;
             struct frecv r[64]; int nr; int live; int unacked; };
static struct fmr *mrs[256]; static int n_mrs;
static struct fqp *qps[256]; static int n_qps;

static void gid_of(int e, int d, union ibv_gid *g)
{
    memset(g, 0, sizeof(*g));
    g->raw[10] = g->raw[11] = 0xff;
    g->raw[12] = 10; g->raw[14] = d; g->raw[15] = 1 + e;
}

int fake_open_contexts(void) { return open_ctxs; }
/* The GID table of every port: an index below 16 set here holds the IPv4
 * address (gid_of) with RoCE type kind - 1; every other index below 16
 * holds a link-local address, type RoCE v1; indices from 16 are empty (a
 * zero GID, ENODATA from the type query). As a RoCE NIC: index 3, IPv4
 * RoCE v2. */
static int gkind[16] = { [3] = 1 + IBV_GID_TYPE_ROCE_V2 }, gid_ex_fail;
static int ib_link;  /* the ports' link layer is InfiniBand: every GID is type IB */
/* As the kernel's sysfs, under $FAKE_SYSFS (directories made by the test):
 * <dev>/ports/1/gid_attrs/types/<index> for the 16 entries in use. */
static void sysfs_sync(void)
{
    const char *root = getenv("FAKE_SYSFS");
    for (int d = 0; root && d < 2; d++)
        for (int i = 0; i < 16; i++) {
            char p[512];
            snprintf(p, sizeof(p), "%s/fake%d/ports/1/gid_attrs/types/%d", root, d, i);
            FILE *f = fopen(p, "w");
            if (!f) continue;
            fputs(!ib_link && gkind[i] == 1 + IBV_GID_TYPE_ROCE_V2 ? "RoCE v2\n" : "IB/RoCE v1\n", f);
            fclose(f);
        }
}
void fake_gid(int i, int kind) { gkind[i] = kind; sysfs_sync(); }
void fake_gid_ex_fail(int on) { gid_ex_fail = on; }  /* the GID type query fails */
void fake_ib(int on) { ib_link = on; sysfs_sync(); }
/* Ports after a move: their state (0: ACTIVE) and whether a port query
 * fails. The device's port count is fake_ports (below). */
static int port_state_knob, port_fail;
void fake_port_state(int st) { port_state_knob = st; }
void fake_port_fail(int on) { port_fail = on; }
static int qdev_fail;
void fake_qdev_fail(int on) { qdev_fail = on; }  /* ibv_query_device fails */
static int gid_queries;
int fake_gid_queries(void) { return gid_queries; }  /* GID table reads, either call */
/* The ports every device has (1 unless set), and one GID table entry whose
 * read fails (port 0: none). Port 2's addresses differ from port 1's in
 * byte 13. */
static int nports = 1, gfail_port, gfail_index;
void fake_ports(int n) { nports = n; }
void fake_gid_fail(int port, int index) { gfail_port = port, gfail_index = index; }
/* After a move the two NICs number apart: a number looked up under the
 * wrong device is one the right device rejects. */
void fake_move(void) { epoch++; counter[0] = 0; counter[1] = 50; }

/* Knobs for the white-box cases (test_ibv.py PROBE). */
static int modify_block, modify_in, port_block, port_in, fail_marker, fail_init, fail_destroy, fail_dereg, err_opcode, async_calls, live_pds;
static uint32_t next_lkey, next_rkey, next_qpn;
static struct fqp *event_qp;
/* on: a port query stays in the provider until it is turned off. */
void fake_port_block(int on) { __atomic_store_n(&port_block, on, __ATOMIC_SEQ_CST); }
int fake_port_in(void) { return __atomic_load_n(&port_in, __ATOMIC_SEQ_CST); }  /* port queries in the provider */
/* The next receive post stays in the provider, before it looks at its
 * requests, until fake_recv_go (or 5 s). */
static int recv_hold, recv_in, recv_go;
void fake_recv_hold(void) { __atomic_store_n(&recv_go, 0, __ATOMIC_SEQ_CST); __atomic_store_n(&recv_hold, 1, __ATOMIC_SEQ_CST); }
int fake_recv_in(void) { return __atomic_load_n(&recv_in, __ATOMIC_SEQ_CST); }
void fake_recv_go(void) { __atomic_store_n(&recv_go, 1, __ATOMIC_SEQ_CST); }
void fake_fail_marker(int nth) { fail_marker = nth; }   /* the nth fence write's post fails */
/* on: a move to RTR stays in the provider until it is turned off. */
void fake_modify_block(int on) { __atomic_store_n(&modify_block, on, __ATOMIC_SEQ_CST); }
int fake_modify_in(void) { return __atomic_load_n(&modify_in, __ATOMIC_SEQ_CST); }
void fake_fail_init(int n) { fail_init = n; }           /* the next n moves to INIT fail */
static int init_skip;
void fake_fail_init_after(int k) { init_skip = k; fail_init = 1; }  /* the move to INIT after the next k fails */
void fake_fail_destroy(int n) { fail_destroy = n; }     /* the next n queue pair destroys fail */
static int destroy_skip, dereg_skip, fail_cq, fail_pd;
void fake_fail_dereg_after(int k) { dereg_skip = k; fail_dereg = 1; }  /* the deregistration after the next k fails */
void fake_fail_destroy_after(int k) { destroy_skip = k; fail_destroy = 1; }  /* the queue pair destroy after the next k fails */
void fake_fail_destroy_cq(int n) { fail_cq = n; }      /* the next n completion queue destroys fail */
void fake_fail_dealloc(int n) { fail_pd = n; }         /* the next n protection domain frees fail */
void fake_fail_dereg(int n) { fail_dereg = n; }         /* the next n deregistrations fail */
void fake_err_opcode(int on) { err_opcode = on; }       /* failed completions carry a receive's opcode */
void fake_next_lkey(uint32_t k) { next_lkey = k; }
void fake_next_rkey(uint32_t k) { next_rkey = k; }  /* the next registration's rkey */
void fake_next_qpn(uint32_t n) { next_qpn = n; }    /* the next queue pair's number */
/* Called once, at the start of the next queue pair destroy or
 * deregistration (the white-box race cases); the last numbers made. */
static void (*on_release)(void);
static uint32_t last_qpn, last_rkey;
void fake_on_release(void (*f)(void)) { on_release = f; }
uint32_t fake_last_qpn(void) { return last_qpn; }
uint32_t fake_last_rkey(void) { return last_rkey; }
static void released(void) { void (*f)(void) = on_release; on_release = NULL; if (f) f(); }
static int create_fail = -1;  /* the create (queue pair or registration) after this many fails, ENOMEM */
void fake_create_fail(int after) { create_fail = after; }
static int create_fails(void) { if (create_fail < 0 || create_fail--) return 0; errno = ENOMEM; return 1; }
void fake_raise_qp_event(struct ibv_qp *q) { event_qp = (struct fqp *)q; }
int fake_async_calls(void) { return async_calls; }
int fake_live_pds(void) { return live_pds; }
int fake_live_qps(void) { int k = 0; for (int i = 0; i < n_qps; i++) k += qps[i]->live; return k; }
int fake_live_mrs(void) { int k = 0; for (int i = 0; i < n_mrs; i++) k += mrs[i]->live; return k; }
static int live_cqs;
int fake_live_cqs(void) { return live_cqs; }
int fake_qp_state(struct ibv_qp *q) { return q->state; }
int fake_qp_receives(struct ibv_qp *q) { return ((struct fqp *)q)->nr; }
int fake_qp_sgid(struct ibv_qp *q) { return ((struct fqp *)q)->sgid; }

static void push(struct fcq *c, struct ibv_wc w) { if (c->n < 256) c->q[c->n++] = w; }

/* Complete a posted receive during the next drain. With a marker error,
 * put that marker at a chosen position in the destructive poll. */
static struct fqp *finish;
static int marker_at;
void fake_drain(struct ibv_qp *q, int at) { finish = (struct fqp *)q; marker_at = at; }

static int poll_cq(struct ibv_cq *cq, int n, struct ibv_wc *wc)
{
    struct fcq *c = (struct fcq *)cq;
    if (finish) {
        if (finish->nr != 1 || finish->q.recv_cq != cq) abort();
        struct ibv_wc w = { .wr_id = finish->r[0].wr_id, .qp_num = finish->q.qp_num,
                            .status = marker_at < 0 ? IBV_WC_WR_FLUSH_ERR : IBV_WC_SUCCESS,
                            .opcode = IBV_WC_RECV_RDMA_WITH_IMM };
        finish->nr--;
        if (marker_at < 0) finish->q.state = IBV_QPS_ERR;
        push(c, w);
        if (marker_at >= 0) {
            if (c->n != 3 || n < 3 || c->q[0].wr_id != 0x6e76736e61706962ULL) abort();
            struct ibv_wc marker = c->q[0];
            marker.status = IBV_WC_RETRY_EXC_ERR;
            memmove(c->q, c->q + 1, marker_at * sizeof(marker));
            c->q[marker_at] = marker;
        }
        finish = NULL;
    }
    int k = c->n < n ? c->n : n;
    memcpy(wc, c->q, k * sizeof(*wc));
    memmove(c->q, c->q + k, (c->n - k) * sizeof(*wc));
    c->n -= k;
    return k;
}

/* A key of device c's (queue pairs here connect within one device). */
static struct fmr *mr_by(uint32_t key, int remote, struct ibv_context *c)
{
    for (int i = 0; i < n_mrs; i++)
        if (mrs[i]->live && mrs[i]->m.context->device == c->device &&
            (remote ? mrs[i]->m.rkey : mrs[i]->m.lkey) == key) return mrs[i];
    return NULL;
}

static int sends_seen;  /* send requests the provider took in, any outcome */
int fake_sends(void) { return __atomic_load_n(&sends_seen, __ATOMIC_SEQ_CST); }
static int post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad)
{
    struct fqp *s = (struct fqp *)qp;
    union ibv_gid me;
    gid_of(epoch, di(qp->context), &me);
    for (; wr; wr = wr->next) {
        __atomic_add_fetch(&sends_seen, 1, __ATOMIC_SEQ_CST);
        if (wr->wr_id == 0x6e76736e61706962ULL && fail_marker && !--fail_marker) { *bad = wr; return ENOMEM; }
        int status = IBV_WC_SUCCESS;
        struct fqp *d = NULL;
        for (int i = 0; i < n_qps; i++)
            if (qps[i]->live && qps[i]->q.context->device == qp->context->device && qps[i]->q.qp_num == s->dest) d = qps[i];
        if (s->q.state != IBV_QPS_RTS || !d || (s->global ? memcmp(s->dgid.raw, me.raw, 16) : s->dlid != 1 + epoch))
            status = IBV_WC_RETRY_EXC_ERR;
        size_t len = 0;
        for (int j = 0; j < wr->num_sge; j++) len += wr->sg_list[j].length;
        if (!status && len) {
            struct fmr *rm = mr_by(wr->wr.rdma.rkey, 1, qp->context);
            if (!rm || wr->wr.rdma.remote_addr < (uintptr_t)rm->m.addr ||
                wr->wr.rdma.remote_addr + len > (uintptr_t)rm->m.addr + rm->m.length)
                status = IBV_WC_REM_ACCESS_ERR;
            char *to = (char *)(uintptr_t)wr->wr.rdma.remote_addr;
            for (int j = 0; !status && j < wr->num_sge; j++) {
                if (!mr_by(wr->sg_list[j].lkey, 0, qp->context)) { status = IBV_WC_LOC_PROT_ERR; break; }
                memcpy(to, (void *)(uintptr_t)wr->sg_list[j].addr, wr->sg_list[j].length);
                to += wr->sg_list[j].length;
            }
        }
        if (!status && wr->opcode == IBV_WR_RDMA_WRITE_WITH_IMM) {
            if (!d->nr) status = IBV_WC_RNR_RETRY_EXC_ERR;
            else {
                struct ibv_wc w = { .wr_id = d->r[0].wr_id, .status = IBV_WC_SUCCESS, .opcode = IBV_WC_RECV_RDMA_WITH_IMM,
                                    .byte_len = len, .imm_data = wr->imm_data, .qp_num = d->q.qp_num,
                                    .wc_flags = IBV_WC_WITH_IMM };
                memmove(d->r, d->r + 1, --d->nr * sizeof(d->r[0]));
                push((struct fcq *)d->q.recv_cq, w);
            }
        }
        if (status || (wr->send_flags & IBV_SEND_SIGNALED)) {
            struct ibv_wc w = { .wr_id = wr->wr_id, .status = status, .qp_num = s->q.qp_num,
                                .opcode = status && err_opcode ? IBV_WC_RECV : IBV_WC_RDMA_WRITE };
            push((struct fcq *)s->q.send_cq, w);
        }
        if (status) { *bad = wr; s->q.state = IBV_QPS_ERR; return 0; }
    }
    return 0;
}

static int post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad)
{
    struct fqp *q = (struct fqp *)qp;
    if (__atomic_exchange_n(&recv_hold, 0, __ATOMIC_SEQ_CST)) {
        __atomic_store_n(&recv_in, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 5000 && !__atomic_load_n(&recv_go, __ATOMIC_SEQ_CST); i++) usleep(1000);
        __atomic_store_n(&recv_in, 0, __ATOMIC_SEQ_CST);
    }
    for (; wr; wr = wr->next) {
        if (q->nr == 64 || (wr->num_sge && !mr_by(wr->sg_list[0].lkey, 0, qp->context))) { *bad = wr; return EINVAL; }
        q->r[q->nr].wr_id = wr->wr_id;
        if (wr->num_sge) q->r[q->nr].sg = wr->sg_list[0];
        q->nr++;
    }
    return 0;
}

/* The NICs a replacement pod got: the devices take the names given, and
 * the list holds the first count of them. With $FAKE_NIC_ROOT, each
 * device's sysfs directory is <root>/<name> (the test links its "device"
 * to a PCI address). */
static int n_devs = 2;
static void nic_paths(void)
{
    const char *root = getenv("FAKE_NIC_ROOT");
    struct ibv_device *all[2] = { &dev0, &dev1 };
    for (int d = 0; root && d < 2; d++) snprintf(all[d]->ibdev_path, sizeof(all[d]->ibdev_path), "%s/%s", root, all[d]->name);
}
void fake_nics(const char *a, const char *b, int count)
{
    snprintf(dev0.name, sizeof(dev0.name), "%s", a);
    snprintf(dev1.name, sizeof(dev1.name), "%s", b);
    n_devs = count;
    devs[0] = &dev0, devs[1] = &dev1, devs[count] = NULL;
    nic_paths();
}
struct ibv_device **(ibv_get_device_list)(int *n)
{
    if (!dev0.ibdev_path[0]) nic_paths();
    if (n) *n = n_devs;
    return devs;
}
void ibv_free_device_list(struct ibv_device **l) { (void)l; }
const char *ibv_get_device_name(struct ibv_device *d) { return d->name; }
static char fail_open[64];  /* the next open of this device fails */
static int opens;
int fake_opens(void) { return opens; }  /* devices opened, ever */
void fake_fail_open(const char *name) { snprintf(fail_open, sizeof(fail_open), "%s", name); }
struct ibv_context *ibv_open_device(struct ibv_device *d)
{
    if (fail_open[0] && !strcmp(fail_open, d->name)) { fail_open[0] = 0; errno = ENODEV; return NULL; }
    opens++;
    struct ibv_context *c = calloc(1, sizeof(*c));
    /* A device file of its own, as rdma-core's: /dev/null here, or the
     * file FAKE_UVERBS names, with a timerfd for its event file
     * (test_rdma_fd_reuse.py). */
    const char *u = getenv("FAKE_UVERBS");
    c->device = d; c->cmd_fd = open(u ? u : "/dev/null", O_RDONLY | O_CLOEXEC);
    c->async_fd = u ? timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC) : open("/dev/null", O_RDONLY | O_CLOEXEC);
    c->ops.poll_cq = poll_cq; c->ops.post_send = post_send; c->ops.post_recv = post_recv;
    open_ctxs++;
    sysfs_sync();
    return c;
}
/* As the kernel: what is left of the device's objects goes with it. The
 * context is not freed: a queue pair left over may still point at it. */
static int fail_close;
void fake_fail_close(int n) { fail_close = n; }  /* the next n closes fail (the device stays open) */
static int close_fail;
void fake_close_fail(int on) { close_fail = on; }  /* the next close fails, the device stays open */
int ibv_close_device(struct ibv_context *c)
{
    if (fail_close && fail_close--) return EIO;
    if (close_fail) { close_fail = 0; return EBUSY; }
    for (int i = 0; i < n_qps; i++) if (qps[i]->q.context == c) qps[i]->live = 0;
    for (int i = 0; i < n_mrs; i++) if (mrs[i]->m.context == c) mrs[i]->live = 0;
    close(c->cmd_fd); close(c->async_fd); open_ctxs--;
    return 0;
}
int ibv_get_async_event(struct ibv_context *c, struct ibv_async_event *e)
{
    async_calls++;
    if (!event_qp || event_qp->q.context != c) { errno = EAGAIN; return -1; }
    e->event_type = IBV_EVENT_QP_FATAL;
    e->element.qp = &event_qp->q;
    __atomic_add_fetch(&event_qp->unacked, 1, __ATOMIC_SEQ_CST);
    event_qp = NULL;
    return 0;
}
void ibv_ack_async_event(struct ibv_async_event *e)
{
    if (e->event_type == IBV_EVENT_QP_FATAL) __atomic_sub_fetch(&((struct fqp *)e->element.qp)->unacked, 1, __ATOMIC_SEQ_CST);
}
/* Each NIC's node GUID goes with the device, not its name; one_guid: both
 * NICs report fake0's (as one device would). */
static int one_guid, zero_guid;
void fake_one_guid(int on) { one_guid = on; }
void fake_zero_guid(int on) { zero_guid = on; }  /* no node GUID (0), in the list and the device's attributes */
static __be64 guid_of(const struct ibv_device *d) { return zero_guid ? 0 : htobe64(0x1000 + (d == &dev1 && !one_guid)); }
__be64 ibv_get_device_guid(struct ibv_device *d) { return guid_of(d); }
static int qdev_calls;
int fake_qdev_calls(void) { return qdev_calls; }  /* ibv_query_device calls */
int ibv_query_device(struct ibv_context *c, struct ibv_device_attr *a)
{
    qdev_calls++;
    memset(a, 0, sizeof(*a));
    a->phys_port_cnt = (uint8_t)nports;
    a->node_guid = guid_of(c->device);
    return qdev_fail ? EIO : 0;
}
/* Port knobs for the restore's checks: lid_add moves every LID; fail_only
 * fails the queries of that port alone; flap: each device's first port
 * query from now is ACTIVE, every later one DOWN, and each answer has a LID
 * of its own (1 + epoch + 100 * the query's number). port_queries counts. */
static int lid_add, fail_only, flap, flap_n[2], port_queries;
void fake_lid_add(int k) { lid_add = k; }
void fake_port_fail_only(int p) { fail_only = p; }
void fake_port_flap(int on) { flap = on; flap_n[0] = flap_n[1] = 0; }
int fake_port_queries(void) { return port_queries; }
int (ibv_query_port)(struct ibv_context *c, uint8_t p, struct _compat_ibv_port_attr *a)
{
    if (p < 1 || p > nports) return EINVAL;
    __atomic_add_fetch(&port_in, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&port_block, __ATOMIC_SEQ_CST)) usleep(1000);
    __atomic_sub_fetch(&port_in, 1, __ATOMIC_SEQ_CST);
    __atomic_add_fetch(&port_queries, 1, __ATOMIC_SEQ_CST);
    if (port_fail || (fail_only && p == fail_only)) return EIO;
    struct ibv_port_attr *x = (struct ibv_port_attr *)a;
    memset(x, 0, sizeof(*x));
    x->state = port_state_knob ? (enum ibv_port_state)port_state_knob : IBV_PORT_ACTIVE; x->lid = 1 + epoch + lid_add; x->gid_tbl_len = 32; x->link_layer = ib_link ? IBV_LINK_LAYER_INFINIBAND : IBV_LINK_LAYER_ETHERNET;
    if (flap) {
        int k = ++flap_n[di(c)];
        x->lid = (uint16_t)(1 + epoch + 100 * k);
        if (k > 1) x->state = IBV_PORT_DOWN;
    }
    return 0;
}
/* static: the probe exports its own ibv_query_gid (the library's). */
static void gid_at(struct ibv_context *c, int p, int i, union ibv_gid *g)
{
    memset(g, 0, sizeof(*g));
    if (i < 0 || i >= 16) return;
    /* A link-local entry changes with a move too (another NIC's MAC), and
     * never equals an IPv4 one (gid_of). */
    if (!gkind[i]) { g->raw[0] = 0xfe; g->raw[1] = 0x80; g->raw[12] = (uint8_t)epoch; g->raw[14] = di(c); g->raw[15] = i; }
    else gid_of(epoch, di(c), g);
    if (p == 2) g->raw[13] = 2;
}
static int gid_block, gid_in;
void fake_gid_block(int on) { __atomic_store_n(&gid_block, on, __ATOMIC_SEQ_CST); }  /* GID queries stay in the provider */
int fake_gid_in(void) { return __atomic_load_n(&gid_in, __ATOMIC_SEQ_CST); }
int ibv_query_gid(struct ibv_context *c, uint8_t p, int i, union ibv_gid *g)
{
    gid_queries++;
    if (__atomic_load_n(&gid_block, __ATOMIC_SEQ_CST)) {
        __atomic_add_fetch(&gid_in, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&gid_block, __ATOMIC_SEQ_CST)) usleep(1000);
        __atomic_sub_fetch(&gid_in, 1, __ATOMIC_SEQ_CST);
    }
    if (p < 1 || p > nports || (p == gfail_port && i == gfail_index)) return -1;
    gid_at(c, p, i, g);
    return 0;
}
/* ibv_query_gid_ex (rdma-core's inline calls this): the entry and its type.
 * Built with NO_GID_EX: a libibverbs older than rdma-core 32, without it. */
#ifndef NO_GID_EX
int _ibv_query_gid_ex(struct ibv_context *c, uint32_t p, uint32_t i, struct ibv_gid_entry *e, uint32_t flags, size_t size)
{
    gid_queries++;
    if (flags || size < sizeof(*e)) return EINVAL;
    if (gid_ex_fail) return EOPNOTSUPP;
    memset(e, 0, sizeof(*e));
    if (p < 1 || (int)p > nports) return EINVAL;
    gid_at(c, p, i, &e->gid);
    if (!memcmp(e->gid.raw, (uint8_t[16]){ 0 }, 16)) return ENODATA;
    e->gid_index = i; e->port_num = p;
    e->gid_type = ib_link ? IBV_GID_TYPE_IB : i < 16 && gkind[i] ? gkind[i] - 1 : IBV_GID_TYPE_ROCE_V1;
    return 0;
}
#endif
int ibv_query_pkey(struct ibv_context *c, uint8_t p, int i, __be16 *k) { (void)c; (void)p; (void)i; *k = 0xffff; return 0; }
int ibv_query_qp(struct ibv_qp *q, struct ibv_qp_attr *a, int m, struct ibv_qp_init_attr *ia)
{ (void)q; (void)a; (void)m; (void)ia; return 0; }
struct ibv_pd *ibv_alloc_pd(struct ibv_context *c) { struct ibv_pd *p = calloc(1, sizeof(*p)); p->context = c; live_pds++; return p; }
/* As the kernel: a protection domain, or a completion queue, still in use by
 * a live object is not destroyed (EBUSY). */
int ibv_dealloc_pd(struct ibv_pd *p)
{
    for (int i = 0; i < n_qps; i++) if (qps[i]->live && qps[i]->q.pd == p) return EBUSY;
    for (int i = 0; i < n_mrs; i++) if (mrs[i]->live && mrs[i]->m.pd == p) return EBUSY;
    if (fail_pd && fail_pd--) return EIO;
    free(p); live_pds--; return 0;
}
struct ibv_mr *(ibv_reg_mr)(struct ibv_pd *pd, void *addr, size_t len, int access)
{
    (void)access;
    if (create_fails()) return NULL;
    struct fmr *m = calloc(1, sizeof(*m));
    m->m.pd = pd; m->m.context = pd->context; m->m.addr = addr; m->m.length = len;
    int d = di(pd->context);
    m->m.lkey = 5000 + 1000 * epoch + counter[d]; m->m.rkey = 7000 + 1000 * epoch + counter[d]++;
    if (next_lkey) m->m.lkey = next_lkey, next_lkey = 0;
    if (next_rkey) m->m.rkey = next_rkey, next_rkey = 0;
    last_rkey = m->m.rkey;
    m->live = 1;
    mrs[n_mrs++] = m;
    return &m->m;
}
int ibv_dereg_mr(struct ibv_mr *m)
{
    released();
    if (fail_dereg && dereg_skip) dereg_skip--;
    else if (fail_dereg && fail_dereg--) return EBUSY;
    ((struct fmr *)m)->live = 0;
    return 0;
}
struct ibv_cq *ibv_create_cq(struct ibv_context *c, int cqe, void *x, struct ibv_comp_channel *ch, int v)
{
    (void)ch; (void)v;
    struct fcq *q = calloc(1, sizeof(*q));
    q->c.context = c; q->c.cqe = cqe; q->c.cq_context = x; q->live = 1;
    live_cqs++;
    return &q->c;
}
int ibv_destroy_cq(struct ibv_cq *c)
{
    for (int i = 0; i < n_qps; i++) if (qps[i]->live && (qps[i]->q.send_cq == c || qps[i]->q.recv_cq == c)) return EBUSY;
    if (fail_cq && fail_cq--) return EIO;
    ((struct fcq *)c)->live = 0; live_cqs--; return 0;
}
struct ibv_qp *ibv_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *a)
{
    if (create_fails()) return NULL;
    struct fqp *q = calloc(1, sizeof(*q));
    q->q.context = pd->context; q->q.pd = pd; q->q.send_cq = a->send_cq; q->q.recv_cq = a->recv_cq;
    q->q.qp_num = 100 + 1000 * epoch + counter[di(pd->context)]++; q->q.state = IBV_QPS_RESET; q->q.qp_type = a->qp_type;
    if (next_qpn) q->q.qp_num = next_qpn, next_qpn = 0;
    last_qpn = q->q.qp_num;
    q->live = 1;
    qps[n_qps++] = q;
    return &q->q;
}
int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *a, int mask)
{
    struct fqp *q = (struct fqp *)qp;
    if ((mask & IBV_QP_STATE) && a->qp_state == IBV_QPS_RTR && __atomic_load_n(&modify_block, __ATOMIC_SEQ_CST)) {
        __atomic_add_fetch(&modify_in, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&modify_block, __ATOMIC_SEQ_CST)) usleep(1000);
        __atomic_sub_fetch(&modify_in, 1, __ATOMIC_SEQ_CST);
    }
    if ((mask & IBV_QP_STATE) && a->qp_state == IBV_QPS_INIT && fail_init) {
        if (init_skip) init_skip--;
        else { fail_init--; return EINVAL; }
    }
    /* The state machine's order: RTR only from INIT, RTS only from RTR. */
    if ((mask & IBV_QP_STATE) && ((a->qp_state == IBV_QPS_RTR && q->q.state != IBV_QPS_INIT) ||
                                  (a->qp_state == IBV_QPS_RTS && q->q.state != IBV_QPS_RTR)))
        return EINVAL;
    if (mask & IBV_QP_DEST_QPN) q->dest = a->dest_qp_num;
    if (mask & IBV_QP_AV)
        q->dgid = a->ah_attr.grh.dgid, q->dlid = a->ah_attr.dlid, q->global = a->ah_attr.is_global, q->sgid = a->ah_attr.grh.sgid_index;
    if (mask & IBV_QP_STATE) q->q.state = a->qp_state;
    return 0;
}
/* As rdma-core: waits until every event of the queue pair is acknowledged. */
int ibv_destroy_qp(struct ibv_qp *q)
{
    released();
    struct fqp *f = (struct fqp *)q;
    for (int i = 0; i < 3000 && __atomic_load_n(&f->unacked, __ATOMIC_SEQ_CST); i++) usleep(1000);
    if (__atomic_load_n(&f->unacked, __ATOMIC_SEQ_CST)) return EBUSY;
    if (fail_destroy && destroy_skip) destroy_skip--;
    else if (fail_destroy && fail_destroy--) return EIO;
    f->live = 0;
    return 0;
}
int ibv_fork_init(void) { return 0; }
const char *ibv_event_type_str(enum ibv_event_type e) { (void)e; return "event"; }
"""

FAKE_MAP = r"""
IBVERBS_1.1 {
  global:
    ibv_get_device_list; ibv_free_device_list; ibv_get_device_name; ibv_get_device_guid; ibv_open_device;
    ibv_close_device; ibv_get_async_event; ibv_ack_async_event; ibv_query_device;
    ibv_query_port; ibv_query_gid; ibv_query_pkey; ibv_query_qp; ibv_alloc_pd;
    ibv_dealloc_pd; ibv_reg_mr; ibv_dereg_mr; ibv_create_cq; ibv_destroy_cq;
    ibv_create_qp; ibv_modify_qp; ibv_destroy_qp; ibv_fork_init; ibv_event_type_str;
  local: *;
};
IBVERBS_1.11 { global: _ibv_query_gid_ex; } IBVERBS_1.1;
FAKE_1 { global: fake_*; };
"""

# Uses verbs as NCCL does: dlopen the library NCCL_IBVERBS_LIB names,
# dlvsym every function at IBVERBS_1.1, and post and poll through the
# context's ops.
APP = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define S(f) __typeof__(&f) p_##f = dlvsym(h, #f, "IBVERBS_1.1")

/* gpushare's "load" passes the GPUs' PCI bus IDs now, as nvsnap-gpu-suspend
 * sent them: by default the ones libcuda reports (the GPUs did not move);
 * $APP_GPUBUS: "none" passes none (an older tool), else these (the driver
 * still reports the captured GPUs'). */
static void pass_gpus(void *h)
{
    void (*set)(int, const char (*)[32]) = dlsym(h, "nvsnap_ibv_gpus");
    const char *e = getenv("APP_GPUBUS");
    static char ids[8][32];
    int n = 0;
    if (!set || (e && !strcmp(e, "none"))) return;
    if (e) {
        for (const char *s = e; *s && n < 8; n++) {
            size_t k = strcspn(s, ",");
            snprintf(ids[n], sizeof(ids[n]), "%.*s", (int)k, s);
            s += k + !!s[k];
        }
    } else {
        void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        int (*count)(int *) = dlsym(cu, "cuDeviceGetCount");
        int (*bus)(char *, int, int) = dlsym(cu, "cuDeviceGetPCIBusId");
        if (count(&n) || n > 8) n = -1;
        for (int j = 0; j < n; j++) if (bus(ids[j], 32, j)) n = -1;
    }
    set(n, (const char (*)[32])ids);
}

int main(int argc, char **argv)
{
    dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);  /* as NCCL's process has it: the PCIe topology reads the GPUs */
    void *h = dlopen(argv[1], RTLD_NOW);
    if (!h) { printf("dlopen %s\n", dlerror()); return 2; }
    int (*fence)(char *, size_t) = dlsym(h, "nvsnap_ibv_fence");
    int (*suspend)(char *, size_t) = dlsym(h, "nvsnap_ibv_suspend");
    int (*restore)(char *, size_t) = dlsym(h, "nvsnap_ibv_restore");
    int (*map)(FILE *) = dlsym(h, "nvsnap_ibv_map");
    int (*connect)(const char *, char *, size_t) = dlsym(h, "nvsnap_ibv_connect");
    void (*open_)(void) = dlsym(h, "nvsnap_ibv_open");
    int (*fds)(int *, int) = dlsym(h, "nvsnap_ibv_fds");
    if (!fds) { printf("no nvsnap_ibv_fds\n"); return 2; }
    struct ibv_device **(*getl)(int *) = dlvsym(h, "ibv_get_device_list", "IBVERBS_1.1");
    S(ibv_open_device); S(ibv_alloc_pd); S(ibv_create_cq); S(ibv_create_qp);
    S(ibv_modify_qp); S(ibv_query_gid);
    struct ibv_mr *(*regmr)(struct ibv_pd *, void *, size_t, int) = dlvsym(h, "ibv_reg_mr", "IBVERBS_1.1");
    struct ibv_port_attr pa;
    int (*qport)(struct ibv_context *, uint8_t, struct ibv_port_attr *) = dlvsym(h, "ibv_query_port", "IBVERBS_1.1");

    int nd;
    struct ibv_device **l = getl(&nd);
    void *fake = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);  /* loaded by the library */
    if (!fake) { printf("the library did not load the real verbs\n"); return 2; }
    int (*open_ctxs)(void) = dlsym(fake, "fake_open_contexts");
    void (*move)(void) = dlsym(fake, "fake_move");
    void (*nics)(const char *, const char *, int) = dlsym(fake, "fake_nics");
    void (*fail_open)(const char *) = dlsym(fake, "fake_fail_open");
    /* argv[2]: the first restore is in a pod with other NICs, "renamed"
     * (nicB and nicA, in this PCI order) or "fewer" (nicB only); "kept"
     * (fake1 and nicC, in this PCI order: fake1 is still here, at the
     * first position), where opening nicC fails once and the restore is
     * retried. */
    const char *pod = argc > 2 ? argv[2] : "";
    /* $APP_GPUS: the process's GPUs from the start (fake_gpus). */
    if (getenv("APP_GPUS")) {
        void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        ((void (*)(const char *))dlsym(cu, "fake_gpus"))(getenv("APP_GPUS"));
    }
    /* The same objects on both devices: their numbers and keys collide. */
    enum { D = 2 };
    struct ibv_qp *a[D], *b[D];
    struct ibv_cq *cq[D];
    uint32_t qa[D], qb[D], rkey[D], lkey[D];
    static char src[D][64], dst[D][64];
    for (int d = 0; d < D; d++) {
        struct ibv_context *c = p_ibv_open_device(l[d]);
        struct ibv_pd *pd = p_ibv_alloc_pd(c);
        struct ibv_mr *ms = regmr(pd, src[d], sizeof(src[d]), 0), *md = regmr(pd, dst[d], sizeof(dst[d]), 7);
        cq[d] = p_ibv_create_cq(c, 64, NULL, NULL, 0);
        struct ibv_qp_init_attr ia = { .send_cq = cq[d], .recv_cq = cq[d], .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 1 } };
        a[d] = p_ibv_create_qp(pd, &ia), b[d] = p_ibv_create_qp(pd, &ia);
        union ibv_gid gid;
        p_ibv_query_gid(c, 1, 3, &gid);
        /* $APP_INIT: the queue pairs stay at INIT, and nothing queries
         * their port ("only"; "fail": the port query fails at INIT). */
        const char *init = getenv("APP_INIT");
        void (*pfail)(int) = dlsym(fake, "fake_port_fail");
        if (!init) qport(c, 1, &pa);
        /* What NCCL keeps and sends its peer: numbers, keys, GID and LID. */
        qa[d] = a[d]->qp_num, qb[d] = b[d]->qp_num, rkey[d] = md->rkey, lkey[d] = ms->lkey;
        struct ibv_qp *pair[2][2] = { { a[d], b[d] }, { b[d], a[d] } };
        for (int i = 0; i < 2; i++) {
            struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1 };
            if (init && !strcmp(init, "fail")) pfail(1);
            p_ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT);
            pfail(0);
            if (init) continue;
            struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                     .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                  .grh = { .dgid = gid, .sgid_index = 3 } } };
            p_ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
            struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
            p_ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE);
        }
    }
    printf("same_numbers=%d\n", qa[0] == qa[1] && lkey[0] == lkey[1] && rkey[0] == rkey[1]);
    struct ibv_wc wc[8];
    int got;
    struct ibv_send_wr *wb;
    for (int round = 0; round < 2; round++) {
        for (int d = 0; d < D; d++) {
            /* A receive on b, posted now, completed by the write after the suspend. */
            struct ibv_recv_wr rw = { .wr_id = 40 + round }, *rb;
            if (b[d]->context->ops.post_recv(b[d], &rw, &rb)) { printf("post_recv failed\n"); return 1; }
            if (getenv("APP_INIT")) continue;  /* INIT can accept receives but cannot send yet. */
            /* A signaled write from a nobody polls before the suspend. */
            struct ibv_sge sg0 = { (uintptr_t)src[d], 4, lkey[d] };
            struct ibv_send_wr w0 = { .wr_id = 7, .sg_list = &sg0, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                      .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)dst[d] + 32, rkey[d] } } };
            if (a[d]->context->ops.post_send(a[d], &w0, &wb)) { printf("post_send failed\n"); return 1; }
        }
        char rep[256];
        /* Round 1 as gpushare does it: fence at "quiesce", then "release". */
        if (round == 1 && fence(rep, sizeof(rep))) { printf("fence: %s\n", rep); return 1; }
        /* NCCL's device files, and the library's copies of them, which the
         * pause checks leave to the suspend. */
        int fv[16], one, nf = fds(fv, 16), cut = fds(&one, 1), dn = 0;
        for (int i = 0; i < nf && i < 16; i++) {
            char p[64], t[64] = "";
            snprintf(p, sizeof(p), "/proc/self/fd/%d", fv[i]);
            ssize_t k = readlink(p, t, sizeof(t) - 1);
            dn += k > 0 && !strncmp(t, "/dev/null", 9);
        }
        /* $APP_QDEV: the release cannot read the devices' port counts. */
        void (*qdev)(int) = dlsym(fake, "fake_qdev_fail");
        if (round == 0 && getenv("APP_QDEV")) qdev(1);
        int sr = suspend(rep, sizeof(rep));
        qdev(0);
        if (sr) { printf("suspend: %s\n", rep); return 1; }
        printf("round=%d fds=%d fds_cut=%d fds_devnull=%d fds_after_suspend=%d\n", round, nf, cut, dn, fds(fv, 8));
        printf("round=%d suspended=%s open_after_suspend=%d\n", round, rep, open_ctxs());
        move();
        if (round == 0 && (!strcmp(pod, "renamed") || !strcmp(pod, "renamedswap"))) nics("nicB", "nicA", 2);
        /* $APP_EVID: what the replacement's NICs or GPUs show at round 0. */
        const char *ev = getenv("APP_EVID");
        if (round == 0 && ev) {
            void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
            void (*gpus)(const char *) = cu ? (void (*)(const char *))dlsym(cu, "fake_gpus") : NULL;
            void (*knob)(int) = dlsym(fake, !strcmp(ev, "ll") ? "fake_ib" : !strcmp(ev, "down") ? "fake_port_state" :
                                             !strcmp(ev, "ports") ? "fake_ports" : "fake_port_fail");
            if (!strcmp(ev, "gpus") && gpus) gpus("0000:1B:00.0,0000:2B:00.0");
            else if (!strcmp(ev, "gpumissing") && gpus) gpus("0000:3B:00.0");
            else if (!strcmp(ev, "ll")) knob(1);
            else if (!strcmp(ev, "down")) knob(IBV_PORT_DOWN);
            else if (!strcmp(ev, "ports")) knob(2);
            else if (!strcmp(ev, "qfail")) knob(1);
        }
        if (round == 0 && !strcmp(pod, "gidretry")) {
            /* The used GID entry (index 3, IPv4 RoCE v2) has no match on
             * the replacement: the first attempt fails at fake0, and so
             * must the retry (fake0 closed again, its GIDs checked again). */
            void (*gid)(int, int) = dlsym(fake, "fake_gid");
            gid(3, 0);
            int r = (pass_gpus(h), restore(rep, sizeof(rep)));
            printf("round=0 first: %d %s\n", r, rep);
        }
        if (round == 1 && !strcmp(pod, "renamedswap")) {
            /* The second checkpoint's NICs swap PCI addresses: every name is
             * here, so the restore matches by name, not by the positions
             * the first restore used (the release forgets them). */
            char l[2][512], t[2][512];
            const char *root = getenv("FAKE_NIC_ROOT");
            for (int i = 0; i < 2; i++) {
                snprintf(l[i], sizeof(l[i]), "%s/%s/device", root, i ? "nicA" : "nicB");
                ssize_t k = readlink(l[i], t[i], sizeof(t[i]) - 1);
                if (k <= 0) return 1;
                t[i][k] = 0;
            }
            for (int i = 0; i < 2; i++) if (unlink(l[i]) || symlink(t[1 - i], l[i])) return 1;
        }
        if (round == 0 && !strcmp(pod, "fewer")) nics("nicB", "nicA", 1);
        if (round == 0 && !strcmp(pod, "none")) nics("nicB", "nicA", 0);
        if (round == 0 && !strcmp(pod, "early")) {
            /* fake0 is missing for the first attempt, which opens nothing
             * (the release's order is not known: no match by position); it
             * is back for the retry, which must then match by name. */
            nics("fake1", "nicC", 2);
            int r = (pass_gpus(h), restore(rep, sizeof(rep)));
            printf("round=0 first: %d %s\n", r, rep);
            nics("fake0", "fake1", 2);
        }
        if (round == 0 && !strcmp(pod, "emptyfirst")) {
            /* Pass 14: the first enumeration finds no device at all; the
             * retry finds both names, in the reverse PCI order. Nothing
             * opened, so nothing may be latched: the retry matches by name. */
            nics("fake0", "fake1", 0);
            int r = (pass_gpus(h), restore(rep, sizeof(rep)));
            printf("round=0 first: %d %s\n", r, rep);
            nics("fake0", "fake1", 2);
            /* Their PCI addresses swapped: by position each would open the
             * other's rail. */
            char l[2][512], t[2][512];
            const char *root = getenv("FAKE_NIC_ROOT");
            for (int i = 0; i < 2; i++) {
                snprintf(l[i], sizeof(l[i]), "%s/fake%d/device", root, i);
                ssize_t k = readlink(l[i], t[i], sizeof(t[i]) - 1);
                if (k <= 0) return 1;
                t[i][k] = 0;
            }
            for (int i = 0; i < 2; i++) if (unlink(l[i]) || symlink(t[1 - i], l[i])) return 1;
        }
        if (round == 0 && !strcmp(pod, "nameretry")) {
            /* Every name is here: the first attempt opens fake0 by name and
             * fails on fake1. Before the retry fake1 is gone (nicC at its
             * position) and the ports changed ($APP_EVID after the first
             * attempt): the retry matches by position, fake0 too. */
            fail_open("fake1");
            int r = (pass_gpus(h), restore(rep, sizeof(rep)));
            printf("round=0 first: %d %s\n", r, rep);
            nics("fake0", "nicC", 2);
            void (*st)(int) = dlsym(fake, "fake_port_state");
            st(IBV_PORT_DOWN);
        }
        if (round == 0 && !strcmp(pod, "namegidretry")) {
            /* Review of #3935: by name, the first attempt opens fake0 and
             * fails on fake1; then every GID and number changes (another
             * epoch) before the retry, which must pick fake0's GIDs again. */
            fail_open("fake1");
            int r = (pass_gpus(h), restore(rep, sizeof(rep)));
            printf("round=0 first: %d %s\n", r, rep);
            move();
        }
        if (round == 0 && (!strcmp(pod, "gidgone") || !strcmp(pod, "gidgonepos"))) {
            /* Pass 16: rail B (fake1, or nicC by position) fails to open;
             * then rail A's used GID (index 3) is gone, its node GUID and
             * port unchanged. The retry must refuse as a fresh restore
             * does ("gidretry"), not publish A's old GID. */
            if (!strcmp(pod, "gidgonepos")) nics("fake1", "nicC", 2);
            fail_open(!strcmp(pod, "gidgone") ? "fake1" : "nicC");
            int r = (pass_gpus(h), restore(rep, sizeof(rep)));
            printf("round=0 first: %d %s\n", r, rep);
            ((void (*)(int, int))dlsym(fake, "fake_gid"))(3, 0);
        }
        if (round == 0 && !strcmp(pod, "namegidcontrol")) move();  /* the same change, no failed attempt */
        if (round == 0 && (!strcmp(pod, "kept") || !strcmp(pod, "returned") || !strcmp(pod, "keptmove"))) {
            nics("fake1", "nicC", 2);
            fail_open("nicC");
            int r = (pass_gpus(h), restore(rep, sizeof(rep)));
            printf("round=0 first: %d %s\n", r, rep);
            /* "returned": before the retry fake0 is back and nicC gone.
             * "keptmove": every GID and number changes before the retry. */
            if (!strcmp(pod, "returned")) nics("fake0", "fake1", 2);
            if (!strcmp(pod, "keptmove")) move();
        }
        if ((pass_gpus(h), restore(rep, sizeof(rep)))) { printf("restore: %s\n", rep); return 1; }
        printf("round=%d restored: %s\n", round, rep);
        char path[] = "/tmp/ibvmapXXXXXX";
        int fd = mkstemp(path);
        FILE *f = fdopen(fd, "w");
        int lines = map(f);
        fclose(f);
        if (connect(path, rep, sizeof(rep))) { printf("connect: %s\n", rep); return 1; }
        unlink(path);
        open_();
        printf("lines=%d\n", lines);
        for (int d = 0; d < D; d++) {
            /* NCCL's numbers and keys, from before. */
            snprintf(src[d], sizeof(src[d]), "hello%d%d", d, round);
            struct ibv_sge sg = { (uintptr_t)src[d], 8, lkey[d] };
            struct ibv_send_wr w = { .wr_id = 9, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE_WITH_IMM,
                                     .send_flags = IBV_SEND_SIGNALED, .imm_data = 77,
                                     .wr = { .rdma = { (uintptr_t)dst[d], rkey[d] } } };
            if (a[d]->context->ops.post_send(a[d], &w, &wb)) { printf("post_send after restore failed\n"); return 1; }
            int held = 0, wrote = 0, recvd = 0, bad = 0;
            for (int t = 0; t < 4 && (got = cq[d]->context->ops.poll_cq(cq[d], 8, wc)) >= 0; t++)
                for (int i = 0; i < got; i++) {
                    if (wc[i].status) { bad++; printf("wc status %d wr_id %lu\n", wc[i].status, (unsigned long)wc[i].wr_id); }
                    else if (wc[i].wr_id == 7 && wc[i].qp_num == qa[d]) held++;
                    else if (wc[i].wr_id == 9 && wc[i].qp_num == qa[d]) wrote++;
                    else if (wc[i].wr_id == (uint64_t)(40 + round) && wc[i].qp_num == qb[d] && wc[i].imm_data == 77) recvd++;
                    else { bad++; printf("unexpected wc wr_id %lu qp %u\n", (unsigned long)wc[i].wr_id, wc[i].qp_num); }
                }
            printf("held=%d wrote=%d recvd=%d bad=%d data=%s\n", held, wrote, recvd, bad,
                   strncmp(dst[d], src[d], 8) ? "wrong" : "ok");
        }
    }
    return 0;
}
"""

# White-box cases: the library's source compiled in, over the same fake
# verbs; each prints key=value words (see the test_ methods below).
PROBE = r"""
#define _GNU_SOURCE
#include <fcntl.h>
#include <malloc.h>
#include <poll.h>
#include <pthread.h>
#include <sys/resource.h>
#include <sys/wait.h>
/* asyncgen: the first poll of an async event wait runs a whole suspend,
 * restore and resume before it returns that the old descriptor is ready. */
static int probe_poll(struct pollfd *p, nfds_t n, int t);
#define poll(p, n, t) probe_poll(p, n, t)
/* openrace: nvsnap_ibv_open stops after its check of the doomed state
 * (NVSNAP_IBV_OPEN_HOOK) until the probe lets it go. */
static int open_pause, open_paused, open_go;
#define NVSNAP_IBV_OPEN_HOOK() do { \
        if (__atomic_load_n(&open_pause, __ATOMIC_SEQ_CST)) { \
            __atomic_store_n(&open_paused, 1, __ATOMIC_SEQ_CST); \
            while (!__atomic_load_n(&open_go, __ATOMIC_SEQ_CST)) usleep(1000); \
        } \
    } while (0)
/* Set once stop_calls is in its wait for verbs calls in progress. */
static int in_drain_wait;
#define NVSNAP_IBV_WAITING_HOOK() __atomic_store_n(&in_drain_wait, 1, __ATOMIC_SEQ_CST)
/* sysfs: the fake's tree, or none. */
#define NVSNAP_IBV_SYSFS (getenv("FAKE_SYSFS") ? getenv("FAKE_SYSFS") : "/nonexistent/sysfs")
/* Counts the broadcasts that let NCCL's held verbs calls go (reopen). */
static int probe_broadcast(pthread_cond_t *c);
#define pthread_cond_broadcast(c) probe_broadcast(c)
/* dupwridrace: a lock of lock_watch that finds it held sets
 * lock_contended (then waits for it as usual). */
static pthread_mutex_t *lock_watch;
static int lock_contended;
static int probe_lock(pthread_mutex_t *m)
{
    if (m != __atomic_load_n(&lock_watch, __ATOMIC_SEQ_CST)) return pthread_mutex_lock(m);
    if (!pthread_mutex_trylock(m)) return 0;
    __atomic_store_n(&lock_contended, 1, __ATOMIC_SEQ_CST);
    return pthread_mutex_lock(m);
}
#define pthread_mutex_lock(m) probe_lock(m)
/* twopollers: pause the first copy of the saved head before it can
 * return. Another application thread polls the same queue meanwhile. */
#include <string.h>
#include <unistd.h>
static const void *saved_head;
static int saved_copy, saved_continue;
static void *probe_copy(void *to, const void *from, size_t len)
{
    void *out = memcpy(to, from, len);
    if (saved_head && from == saved_head && !__atomic_exchange_n(&saved_copy, 1, __ATOMIC_SEQ_CST))
        while (!__atomic_load_n(&saved_continue, __ATOMIC_SEQ_CST)) usleep(1000);
    return out;
}
#define memcpy(to, from, len) probe_copy(to, from, len)
/* nomem: the library's malloc and realloc fail while fail_alloc is set. */
static int fail_alloc;
static void *probe_malloc(size_t n) { return __atomic_load_n(&fail_alloc, __ATOMIC_SEQ_CST) ? NULL : malloc(n); }
static void *probe_realloc(void *p, size_t n) { return __atomic_load_n(&fail_alloc, __ATOMIC_SEQ_CST) ? NULL : realloc(p, n); }
#define malloc(n) probe_malloc(n)
#define realloc(p, n) probe_realloc(p, n)
#include "nvsnap_ibv.c"
#undef memcpy
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <sys/prctl.h>
static void deny_kcmp(void)
{
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_kcmp, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog prog = { sizeof(f) / sizeof(f[0]), f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &prog)) exit(9);
}

/* logstall: a restore on its own thread. */
static char stall_rep[512];
static int stall_r, stall_done;
static void *stall_restore(void *x)
{
    (void)x;
    stall_r = nvsnap_ibv_restore(stall_rep, sizeof(stall_rep));
    __atomic_store_n(&stall_done, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

/* suspstallkcmp: a release on its own thread. */
static void *stall_suspend(void *x)
{
    (void)x;
    stall_r = nvsnap_ibv_suspend(stall_rep, sizeof(stall_rep));
    __atomic_store_n(&stall_done, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

/* Run fn on a thread with stderr a full pipe nobody reads; report whether
 * omu was free while it waited on its log write, then drain the pipe. */
static int stall_run(void *(*fn)(void *))
{
    static char junk[65536];
    int pf[2], saved = dup(2);
    if (saved < 0 || pipe2(pf, O_CLOEXEC)) return printf("setup3\n"), 1;
    fcntl(pf[1], F_SETFL, O_NONBLOCK);
    while (write(pf[1], junk, sizeof(junk)) > 0) {}
    fcntl(pf[1], F_SETFL, 0);
    dup2(pf[1], 2);
    pthread_t t;
    if (pthread_create(&t, NULL, fn, NULL)) return printf("setup4\n"), 1;
    usleep(300000);
    struct timespec dl;
    clock_gettime(CLOCK_REALTIME, &dl);
    dl.tv_sec += 2;
    int omu_free = pthread_mutex_timedlock(&omu, &dl) == 0;
    if (omu_free) pthread_mutex_unlock(&omu);
    int stalled = !__atomic_load_n(&stall_done, __ATOMIC_SEQ_CST);
    fcntl(pf[0], F_SETFL, O_NONBLOCK);
    /* What was logged (after the junk), searched for the pin diagnostic;
     * the last bytes of each read are kept, for a line split across two. */
    static char seen[65536 + 128];
    size_t kept = 0;
    int saw_pin = 0;
    for (int done = 0; !done;) {
        done = __atomic_load_n(&stall_done, __ATOMIC_SEQ_CST);
        ssize_t r;
        while ((r = read(pf[0], seen + kept, sizeof(seen) - kept - 1)) > 0) {
            kept += r;
            seen[kept] = 0;
            for (size_t i = 0; i + 1 < kept; i++) if (!seen[i]) seen[i] = ' ';  /* the junk is NULs */
            saw_pin |= strstr(seen, "no proven copy of file") != NULL;
            size_t tail = kept < 64 ? kept : 64;
            memmove(seen, seen + kept - tail, tail);
            kept = tail;
        }
        if (!done) usleep(1000);
    }
    pthread_join(t, NULL);
    dup2(saved, 2);
    printf("omu_free=%d stalled=%d saw_pin=%d first=%d\nfirst_reply: %s\n", omu_free, stalled, saw_pin, stall_r,
           stall_rep);
    return 0;
}

/* Before each restore, gpushare's "load" passes the GPUs' bus IDs as the
 * tool sends them: here libcuda's (the GPUs did not move). */
static void tool_gpus(void)
{
    static char ids[NVSNAP_IBV_MAX_GPUS][32];
    int n = -1;
    topo_syms();
    if (topo_count && topo_get && topo_bus && topo_count(&n) == CUDA_SUCCESS && n > 0 && n <= NVSNAP_IBV_MAX_GPUS) {
        for (int j = 0; j < n; j++) {
            CUdevice d;
            if (topo_get(&d, j) != CUDA_SUCCESS || topo_bus(ids[j], 32, d) != CUDA_SUCCESS) n = -1;
        }
    } else {
        n = -1;
    }
    nvsnap_ibv_gpus(n, (const char (*)[32])ids);
}
#define nvsnap_ibv_restore(r, n) (tool_gpus(), nvsnap_ibv_restore(r, n))
#undef malloc
#undef realloc
#undef poll
#undef pthread_cond_broadcast
#undef pthread_mutex_lock
static int gate_opens;
static int probe_broadcast(pthread_cond_t *c)
{
    if (c == &gcv) __atomic_add_fetch(&gate_opens, 1, __ATOMIC_SEQ_CST);
    return pthread_cond_broadcast(c);
}

#define FK(ret, name, ...) static ret (*name)(__VA_ARGS__)
FK(void, fake_drain, struct ibv_qp *, int);
FK(void, fake_move, void); FK(void, fake_port_block, int); FK(void, fake_fail_marker, int);
FK(void, fake_next_rkey, uint32_t); FK(void, fake_next_qpn, uint32_t); FK(void, fake_create_fail, int);
FK(void, fake_gid_block, int); FK(int, fake_gid_in, void);
FK(void, fake_fail_init, int); FK(void, fake_fail_destroy, int); FK(void, fake_fail_close, int); FK(void, fake_err_opcode, int); FK(void, fake_next_lkey, uint32_t);
FK(void, fake_modify_block, int); FK(int, fake_modify_in, void); FK(void, fake_fail_dereg, int);
FK(void, fake_raise_qp_event, struct ibv_qp *); FK(int, fake_async_calls, void); FK(int, fake_live_pds, void);
FK(int, fake_qp_state, struct ibv_qp *); FK(int, fake_qp_receives, struct ibv_qp *); FK(int, fake_port_in, void);
FK(void, fake_ports, int); FK(void, fake_gid_fail, int, int);
FK(void, fake_on_release, void (*)(void)); FK(uint32_t, fake_last_qpn, void); FK(uint32_t, fake_last_rkey, void);
FK(void, fake_gid, int, int); FK(void, fake_gid_ex_fail, int); FK(int, fake_qp_sgid, struct ibv_qp *); FK(void, fake_ib, int); FK(int, fake_gid_queries, void);
FK(void, fake_recv_hold, void); FK(int, fake_recv_in, void); FK(void, fake_recv_go, void); FK(int, fake_sends, void);
static void fakes(void)
{
#define G(name) *(void **)&name = dlsym(real_lib, #name); if (!name) { printf("no %s\n", #name); exit(2); }
    G(fake_next_rkey); G(fake_next_qpn); G(fake_create_fail); G(fake_gid_block); G(fake_gid_in);
    G(fake_drain);
    G(fake_move); G(fake_port_block); G(fake_fail_marker); G(fake_fail_init); G(fake_fail_destroy); G(fake_fail_close); G(fake_err_opcode);
    G(fake_modify_block); G(fake_modify_in); G(fake_fail_dereg);
    G(fake_next_lkey); G(fake_raise_qp_event); G(fake_async_calls); G(fake_live_pds); G(fake_qp_state);
    G(fake_qp_receives); G(fake_port_in); G(fake_gid); G(fake_gid_ex_fail); G(fake_qp_sgid); G(fake_ib); G(fake_gid_queries);
    G(fake_ports); G(fake_gid_fail); G(fake_on_release); G(fake_last_qpn); G(fake_last_rkey);
    G(fake_recv_hold); G(fake_recv_in); G(fake_recv_go); G(fake_sends);
#undef G
}

static char rep[256];

/* "othercollide race": a remap's reservation of the numbers the provider
 * just gave, made from inside the provider's destroy (see fake_on_release). */
static union ibv_gid race_gid;
static uint32_t race_q, race_k;
static void race_reserve(int kind)
{
    pthread_mutex_lock(&omu);
    struct avoid_set *a = avoid_get(&avoid, &n_avoid, &race_gid);
    if (kind) map_put(&a->k, race_k = fake_last_rkey(), 1);
    else map_put(&a->q, race_q = fake_last_qpn(), 1);
    avoid_epoch++;
    pthread_mutex_unlock(&omu);
}
static void race_reserve_qpn(void) { race_reserve(0); }
static void race_reserve_rkey(void) { race_reserve(1); }
static struct ibv_context *ctx;
static struct ibv_pd *pd;
static struct ibv_cq *cq;
static struct ibv_qp *qa, *qb;
static struct ibv_mr *mr;
static char buf[64];

static void up(int qps)
{
    int nd;
    struct ibv_device **l = ibv_get_device_list(&nd);
    ctx = ibv_open_device(l[0]);
    fakes();
    if (!qps) return;
    pd = ibv_alloc_pd(ctx);
    mr = ibv_reg_mr(pd, buf, sizeof(buf), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    cq = ibv_create_cq(ctx, 64, NULL, NULL, 0);
    if (qps == 2) return;  /* the domain, registration and queue, no connected pair */
    struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                   .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
    qa = ibv_create_qp(pd, &ia), qb = ibv_create_qp(pd, &ia);
    union ibv_gid gid;
    ibv_query_gid(ctx, 1, 3, &gid);
    struct ibv_port_attr pa;
    (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
    struct ibv_qp *pair[2][2] = { { qa, qb }, { qb, qa } };
    for (int i = 0; i < 2; i++) {
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                 .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                              .grh = { .dgid = gid, .sgid_index = 3 } } };
        ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
        struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
        ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE);
    }
}

/* fabmap / remap: this process's own lines, as the tool merges them */
static int reconnect(void)
{
    char path[] = "/tmp/ibvmapXXXXXX";
    FILE *f = fdopen(mkstemp(path), "w");
    nvsnap_ibv_map(f);
    fclose(f);
    int r = nvsnap_ibv_connect(path, rep, sizeof(rep));
    unlink(path);
    if (r) printf("connect: %s\n", rep);
    return r;
}

/* reconnect() with the exchange changed: without the queue pair row of
 * qpn ("omit"), without the port rows ("noport"), with another new number
 * for qpn ("bump"), with a second row for qpn giving alt ("dupq"), with a
 * second port row giving another LID ("dupp"), with a second row for each
 * key giving another new key ("dupk"), without the first key row
 * ("nokey"), without any key row ("nokeys"), without the key count rows
 * ("nocount"), with every row twice ("twice"),
 * with no file to read
 * ("unreadable"), or as it is. */
static char drop_gid[33];  /* "nogid": leave out every row of this old GID (hex) */
static char add_row[96];   /* "addrow": one more line */
/* "bump", "lidbump", "gidbump": the value the exchange had (installed by
 * the first connect) and the one it gives instead, as a reply prints them. */
static char edit_was[160], edit_now[160];
static int reconnect_edited(const char *how, uint32_t qpn, uint32_t alt)
{
    char full[] = "/tmp/ibvmapXXXXXX", path[] = "/tmp/ibvmapXXXXXX", w1[160], w2[160];
    FILE *f = fdopen(mkstemp(full), "w+");
    FILE *o = fdopen(mkstemp(path), "w");
    nvsnap_ibv_map(f);
    rewind(f);
    int keys = 0, silent = 0;
    while (fscanf(f, "%159s %159s", w1, w2) == 2) {
        /* ibvq:<32 hex>:<qpn>[:<sender>] */
        int row = !strncmp(w1, "ibvq:", 5) && strlen(w1) > 38 && strtoul(w1 + 38, NULL, 10) == qpn;
        /* "silent": a queue pair row from a second sender on the port, which
         * sends no key count row. */
        if (!strncmp(w1, "ibvq:", 5) && !strcmp(how, "silent") && !silent++) fprintf(o, "%.38s99999:7 12345\n", w1);
        if ((row && !strcmp(how, "omit")) || (!strncmp(w1, "ibvp:", 5) && !strcmp(how, "noport"))) continue;
        if (!strcmp(how, "nogid") && !strncmp(w1 + 5, drop_gid, 32)) continue;
        if (!strncmp(w1, "ibvk:", 5) && ((!strcmp(how, "nokey") && !keys++) || !strcmp(how, "nokeys"))) continue;
        if (!strncmp(w1, "ibvn:", 5) && !strcmp(how, "nocount")) continue;
        if (row && !strcmp(how, "bump")) {
            snprintf(edit_was, sizeof(edit_was), "%s", w2);
            snprintf(w2, sizeof(w2), "%lu", strtoul(w2, NULL, 10) + 1);
            snprintf(edit_now, sizeof(edit_now), "%s", w2);
        }
        if (row && !strcmp(how, "qjunk")) strncat(w2, "junk", sizeof(w2) - strlen(w2) - 1);  /* "1101junk" */
        /* "lidbump" / "gidbump": the port's new LID, or the last byte of its new GID, changed */
        if (!strncmp(w1, "ibvp:", 5) && !strcmp(how, "lidbump")) {
            char *lid = strrchr(w2, ':');
            snprintf(edit_was, sizeof(edit_was), "%s", lid + 1);
            snprintf(lid + 1, sizeof(w2) - (lid + 1 - w2), "%lu", strtoul(lid + 1, NULL, 10) + 7);
            snprintf(edit_now, sizeof(edit_now), "%s", lid + 1);
        }
        if (!strncmp(w1, "ibvp:", 5) && !strcmp(how, "gidbump")) {
            snprintf(edit_was, sizeof(edit_was), "%.32s", w2);
            w2[31] = w2[31] == 'f' ? 'e' : 'f';
            snprintf(edit_now, sizeof(edit_now), "%.32s", w2);
        }
        /* "nosep": qpn's row with no blank between its two words: the name
         * padded to 159 characters with zeros before the sender token, the
         * value right after it. */
        if (row && !strcmp(how, "nosep")) {
            char *tok = strrchr(w1, ':') + 1;
            fprintf(o, "%.*s%0*lu%s\n", (int)(tok - w1), w1, (int)(159 - (tok - w1)), strtoul(tok, NULL, 10), w2);
            continue;
        }
        /* "wrapcount": 256 more senders on the port, each counting 0xffffff
         * key rows, and one counting 256: 2^32 more key rows in all, which a
         * 32-bit total would read as none. "growcount": 40 more senders
         * counting 0 key rows (a count of 0 is valid), so the count table
         * outgrows its first allocation, then a malformed row. */
        if (!strncmp(w1, "ibvn:", 5) && !strcmp(how, "wrapcount") && !silent++) {
            for (int i = 0; i < 256; i++) fprintf(o, "%.38s%d 16777215\n", w1, 1000 + i);
            fprintf(o, "%.38s1256 256\n", w1);
        }
        if (!strncmp(w1, "ibvn:", 5) && !strcmp(how, "growcount") && !silent++)
            for (int i = 0; i < 40; i++) fprintf(o, "%.38s%d 0\n", w1, 2000 + i);
        fprintf(o, "%s %s\n", w1, w2);
        if (row && !strcmp(how, "dupq")) fprintf(o, "%s %u\n", w1, alt);
        if (!strcmp(how, "twice")) fprintf(o, "%s %s\n", w1, w2);
        /* "portshort": the port row again with a cut value; "maxtoken": a
         * queue pair row whose sender is the table's empty-slot value. */
        if (!strncmp(w1, "ibvp:", 5) && !strcmp(how, "portshort")) fprintf(o, "%s 0\n", w1);
        if (!strncmp(w1, "ibvq:", 5) && !strcmp(how, "maxtoken") && !silent++) fprintf(o, "%.38s99999:4294967295 12345\n", w1);
        if (!strncmp(w1, "ibvk:", 5) && !strcmp(how, "dupk")) fprintf(o, "%s %lu\n", w1, strtoul(w2, NULL, 10) + 1);
        if (!strncmp(w1, "ibvp:", 5) && !strcmp(how, "dupp")) {
            char *lid = strrchr(w2, ':');
            fprintf(o, "%s %.*s:%lu\n", w1, (int)(lid - w2), w2, strtoul(lid + 1, NULL, 10) + 7);
        }
    }
    /* "dangling": a last queue pair row with no value; "foreign": a line
     * of another record type (fabric handles share the file). */
    if (!strcmp(how, "dangling")) fprintf(o, "ibvq:%s:99999\n", drop_gid[0] ? drop_gid : "00000000000000000000000000000000");
    if (!strcmp(how, "wsdangling") || !strcmp(how, "growcount"))
        fprintf(o, "  ibvq:%s:99999\n", "00000000000000000000000000000000");
    if (!strcmp(how, "foreign")) fprintf(o, "fabric:0123456789abcdef 42\n");
    if (!strcmp(how, "addrow")) fprintf(o, "%s\n", add_row);
    /* "portless": key rows for a GID that has no port row */
    if (!strcmp(how, "portless"))
        fprintf(o, "ibvn:%s:77 1\nibvk:%s:424242 5\n", "55555555555555555555555555555555", "55555555555555555555555555555555");
    fclose(f);
    fclose(o);
    unlink(full);
    if (!strcmp(how, "unreadable")) unlink(path);
    char dir[] = "/tmp/ibvmapXXXXXX";
    const char *cpath = path;
    if (!strcmp(how, "dir")) cpath = mkdtemp(dir);  /* opens, but reading it fails (EISDIR) */
    int r = nvsnap_ibv_connect(cpath, rep, sizeof(rep));
    if (!strcmp(how, "dir")) rmdir(dir);
    unlink(path);
    if (r) printf("connect: %s\n", rep);
    return r;
}

/* suspend, "move to another node", restore, exchange, reconnect, resume */
static int cycle(void)
{
    if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), -1;
    fake_move();
    if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), -1;
    if (reconnect()) return -1;
    nvsnap_ibv_open();
    return 0;
}

static int poll_calls, repolled;
static int probe_poll(struct pollfd *p, nfds_t n, int t)
{
    if (!getenv("ASYNCGEN")) return poll(p, n, t);
    if (poll_calls++) { repolled = 1; errno = EBADF; return -1; }
    int r = cycle();
    p[0].revents = POLLIN, p[1].revents = 0;
    return r ? -1 : 1;
}

static void *query_port(void *a)
{
    struct ibv_port_attr pa;
    (void)a;
    (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
    return NULL;
}
static void *alloc_pd(void *a) { (void)a; return ibv_alloc_pd(ctx); }
static int sus_rc;
static void *suspend_t(void *a) { (void)a; sus_rc = nvsnap_ibv_suspend(rep, sizeof(rep)); return NULL; }
static void *open_t(void *a) { (void)a; nvsnap_ibv_open(); return NULL; }
static int fence_rc;
static struct ibv_qp *rtr_qp;
static uint32_t rtr_dest;
static int rtr_rc;
static void *rtr_t(void *a)
{
    (void)a;
    struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = rtr_dest,
                             .ah_attr = { .is_global = 1, .dlid = 1, .port_num = 1, .grh = { .sgid_index = 4 } } };
    rtr_rc = ibv_modify_qp(rtr_qp, &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
    return NULL;
}
static void *fence_t(void *a) { (void)a; __atomic_store_n(&fence_rc, nvsnap_ibv_fence(rep, sizeof(rep)), __ATOMIC_SEQ_CST); return NULL; }
static struct ibv_async_event ev;
static int got_event;
static void *event_t(void *a)
{
    if (ibv_get_async_event(ctx, &ev)) return NULL;
    __atomic_store_n(&got_event, 1, __ATOMIC_SEQ_CST);
    if (!a) return NULL;
    usleep(300000);
    ibv_ack_async_event(&ev);
    return NULL;
}
static int sent;
static void *send_t(void *a)
{
    (void)a;
    struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
    struct ibv_send_wr w = { .wr_id = 11, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                             .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)buf + 32, mr->rkey } } }, *b;
    qa->context->ops.post_send(qa, &w, &b);
    __atomic_store_n(&sent, 1, __ATOMIC_SEQ_CST);
    return NULL;
}
/* dupwridrace: two threads post a receive with the same wr_id to qa. */
static struct ibv_sge race_sa, race_sb;
static struct ibv_recv_wr race_a, race_b;
static int race_ra = -1, race_rb = -1;
static void *post_a(void *a) { (void)a; struct ibv_recv_wr *rb; __atomic_store_n(&race_ra, qa->context->ops.post_recv(qa, &race_a, &rb), __ATOMIC_SEQ_CST); return NULL; }
static void *post_b(void *a) { (void)a; struct ibv_recv_wr *rb; __atomic_store_n(&race_rb, qa->context->ops.post_recv(qa, &race_b, &rb), __ATOMIC_SEQ_CST); return NULL; }
/* qb writes with immediate data to qa: the receive at the head of qa's
 * queue completes; 1 if NCCL polls its completion (wr_id 7). */
static int complete_one(void)
{
    struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
    struct ibv_send_wr w = { .wr_id = 12, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE_WITH_IMM, .imm_data = 5,
                             .wr = { .rdma = { (uintptr_t)buf + 48, mr->rkey } } }, *b;
    if (qb->context->ops.post_send(qb, &w, &b)) return 0;
    struct ibv_wc wc[8];
    int ok = 0, n = cq->context->ops.poll_cq(cq, 8, wc);
    for (int i = 0; i < n; i++) ok += wc[i].wr_id == 7 && wc[i].status == IBV_WC_SUCCESS && (wc[i].opcode & IBV_WC_RECV);
    return ok;
}
/* smallstack: one chain of receives, then one of sends, posted from a
 * thread with a 16 KiB stack, as an application thread may have. */
#define BIG 4096
static struct ibv_recv_wr big_r[BIG], *big_rb;
static struct ibv_send_wr big_s[BIG], *big_sb;
static struct ibv_sge big_sg;
static struct ibv_qp *big_qp;
static int big_rr, big_sr;
static void *post_big(void *a)
{
    (void)a;
    big_rb = NULL, big_sb = NULL;
    big_rr = big_qp->context->ops.post_recv(big_qp, big_r, &big_rb);
    big_sr = big_qp->context->ops.post_send(big_qp, big_s, &big_sb);
    return NULL;
}
static int post_small_stack(struct ibv_qp *q)
{
    pthread_attr_t at;
    pthread_t th;
    big_qp = q;
    pthread_attr_init(&at);
    if (pthread_attr_setstacksize(&at, 16384)) return -1;
    if (pthread_create(&th, &at, post_big, NULL)) return -1;
    pthread_join(th, NULL);
    pthread_attr_destroy(&at);
    return 0;
}
static void *leave_later(void *a) { (void)a; usleep(100000); __atomic_sub_fetch(&inflight, 1, __ATOMIC_SEQ_CST); return NULL; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }

/* maprace: a reader looks up a key that is always there while the table grows. */
static struct u32map *cur;
static int stop_reader;
static long misses, reads;
static void *reader(void *a)
{
    (void)a;
    while (!__atomic_load_n(&stop_reader, __ATOMIC_SEQ_CST)) {
        struct u32map *m = __atomic_load_n(&cur, __ATOMIC_SEQ_CST);
        uint32_t v;
        if (m) { reads++; if (map_get(m, 1, &v) || v != 1) misses++; }
    }
    return NULL;
}

/* libnvsnap_gpushare's hook, as the probe's own: which verbs files it
 * holds a reference to now. */
static int kept_fd[64];
/* open handovers, and those of a number not open when handed over */
static int rv_opens, rv_open_closed, rv_drops;
/* keepomu: calls counted; under_omu, those made with omu held (the hook
 * waits for libnvsnap_gpushare's keeper and may log). ko_block: the first
 * handover after it is set blocks on a full stderr pipe, as a keeper start
 * logging would, until ko_watch has seen whether omu is free meanwhile. */
static int ko_calls, ko_under, ko_block, ko_in, ko_free, ko_stop, ko_pipe = -1;
__attribute__((visibility("default"))) void nvsnap_gpushare_rdma_fd(int fd, int open)
{
    if (fd >= 0 && fd < 64) kept_fd[fd] = open;
    if (open) { rv_opens++; if (fcntl(fd, F_GETFD) < 0) rv_open_closed++; } else rv_drops++;
    __atomic_add_fetch(&ko_calls, 1, __ATOMIC_SEQ_CST);
    if (pthread_mutex_trylock(&omu)) __atomic_add_fetch(&ko_under, 1, __ATOMIC_SEQ_CST);
    else pthread_mutex_unlock(&omu);
    if (open && __atomic_exchange_n(&ko_block, 0, __ATOMIC_SEQ_CST)) {
        __atomic_store_n(&ko_in, 1, __ATOMIC_SEQ_CST);
        if (write(2, "keeper start: blocked on a full stderr\n", 39) < 0) {}
        __atomic_store_n(&ko_in, 2, __ATOMIC_SEQ_CST);
    }
}
static void *ko_watch(void *x)
{
    for (int i = 0; i < 10000 && __atomic_load_n(&ko_in, __ATOMIC_SEQ_CST) != 1; i++) usleep(1000);
    for (int i = 0; i < 3000 && __atomic_load_n(&ko_in, __ATOMIC_SEQ_CST) == 1; i++) {
        if (!pthread_mutex_trylock(&omu)) { pthread_mutex_unlock(&omu); ko_free = 1; break; }
        usleep(1000);
    }
    char b[4096];
    fcntl(ko_pipe, F_SETFL, O_NONBLOCK);
    while (!__atomic_load_n(&ko_stop, __ATOMIC_SEQ_CST)) if (read(ko_pipe, b, sizeof(b)) <= 0) usleep(1000);
    return x;
}

static void *poll_saved(void *out)
{
    if (cq->context->ops.poll_cq(cq, 1, out) != 1) abort();
    return NULL;
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    pthread_t t, t2;
    dlopen("libcuda.so.1", RTLD_NOW | RTLD_GLOBAL);  /* as NCCL's process has it: the PCIe topology reads the GPUs */
    if (!strcmp(c, "twopollers")) {
        up(1);
        for (int i = 0; i < 3; i++) {
            struct ibv_send_wr w = { .wr_id = 80 + i, .opcode = IBV_WR_RDMA_WRITE, .send_flags = IBV_SEND_SIGNALED }, *bad;
            if (qa->context->ops.post_send(qa, &w, &bad)) return 3;
        }
        if (nvsnap_ibv_fence(rep, sizeof(rep))) return 4;
        nvsnap_ibv_open();
        struct vcq *q = (struct vcq *)cq;
        saved_head = q->held;
        struct ibv_wc wc[4] = {0};
        if (pthread_create(&t, NULL, poll_saved, &wc[0])) return 5;
        while (!__atomic_load_n(&saved_copy, __ATOMIC_SEQ_CST)) usleep(1000);
        poll_saved(&wc[1]);
        __atomic_store_n(&saved_continue, 1, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        saved_head = NULL;
        /* A partial drain leaves the third completion for the next
         * fence, ahead of a fourth completion from the provider. */
        struct ibv_send_wr w = { .wr_id = 83, .opcode = IBV_WR_RDMA_WRITE, .send_flags = IBV_SEND_SIGNALED }, *bad;
        if (qa->context->ops.post_send(qa, &w, &bad) || nvsnap_ibv_fence(rep, sizeof(rep))) return 6;
        nvsnap_ibv_open();
        if (cq->context->ops.poll_cq(cq, 2, wc + 2) != 2) return 7;
        int ok = 1;
        for (int i = 0; i < 4; i++) if (wc[i].wr_id != (uint64_t)(80 + i)) ok = 0;
        printf("ordered=%d more=%d\n", ok, cq->context->ops.poll_cq(cq, 1, wc));
        return 0;
    }
    if (!strcmp(c, "keepomu")) {
        /* Invariant 12: the release and the restore hand verbs files over
         * to libnvsnap_gpushare (which waits for its keeper, and may start
         * one and log) only with omu released. The first handover of the
         * restore blocks on a full stderr pipe: omu must be free then. */
        up(1);
        int p[2];
        char z[4096] = { 0 };
        if (pipe(p)) return 3;
        fcntl(p[1], F_SETFL, O_NONBLOCK);
        while (write(p[1], z, sizeof(z)) > 0) {}
        fcntl(p[1], F_SETFL, 0);
        int olderr = dup(2);
        ko_pipe = p[0];
        int d0 = rv_drops;
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        int sus_drops = rv_drops - d0;  /* delivered by the suspend itself, before any restore */
        fake_move();
        __atomic_store_n(&ko_calls, 0, __ATOMIC_SEQ_CST);
        int sus_under = __atomic_exchange_n(&ko_under, 0, __ATOMIC_SEQ_CST);
        tool_gpus();  /* "load" passes the bus IDs (and logs them) before the restore, not inside it */
        dup2(p[1], 2);
        __atomic_store_n(&ko_block, 1, __ATOMIC_SEQ_CST);
        pthread_create(&t, NULL, ko_watch, NULL);
        int r = (nvsnap_ibv_restore)(rep, sizeof(rep));
        __atomic_store_n(&ko_stop, 1, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        dup2(olderr, 2);
        printf("restore=%d suspend_under_omu=%d restore_calls=%d restore_under_omu=%d blocked=%d "
               "omu_free_while_blocked=%d suspend_drops=%d\n", r, sus_under, ko_calls, ko_under, ko_in == 2, ko_free,
               sus_drops);
        return 0;
    }
    if (!strcmp(c, "suspclosefail")) {
        /* A device whose close fails in the release stays open: the keeper
         * keeps its references (its files are still told as NCCL's). */
        up(0);
        int cmd = ((struct vctx *)ctx)->real->cmd_fd, as = ((struct vctx *)ctx)->real->async_fd;
        ((void (*)(int))dlsym(real_lib, "fake_close_fail"))(1);
        int d0 = rv_drops;
        int r = nvsnap_ibv_suspend(rep, sizeof(rep));
        for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
        printf("suspend=%d kept_after=%d still_open=%d drops=%d reply=%s\n", r, kept_fd[cmd] && kept_fd[as],
               fcntl(cmd, F_GETFD) >= 0 && fcntl(as, F_GETFD) >= 0, rv_drops - d0, rep);
        return 0;
    }
    if (!strcmp(c, "devclosefail")) {
        /* Review of #4181: a close that fails leaves the device's files
         * open, so their references are kept (handed over again). */
        up(0);
        int cmd = ((struct vctx *)ctx)->real->cmd_fd, as = ((struct vctx *)ctx)->real->async_fd;
        int opened = kept_fd[cmd] && kept_fd[as];
        ((void (*)(int))dlsym(real_lib, "fake_close_fail"))(1);
        int r = ibv_close_device(ctx);
        printf("opened=%d close=%d kept_after=%d still_open=%d\n", opened, r, kept_fd[cmd] && kept_fd[as],
               fcntl(cmd, F_GETFD) >= 0 && fcntl(as, F_GETFD) >= 0);
        return 0;
    }
    if (!strcmp(c, "maprace")) {
        pthread_create(&t, NULL, reader, NULL);
        for (int it = 0; it < 4000; it++) {
            struct u32map *m = calloc(1, sizeof(*m));
            map_put(m, 1, 1);
            __atomic_store_n(&cur, m, __ATOMIC_SEQ_CST);
            for (uint32_t k = 2; k < 2000; k++) map_put(m, k, k);
        }
        __atomic_store_n(&stop_reader, 1, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        printf("misses=%ld reads_ok=%d\n", misses, reads > 0);
        return 0;
    }
    if (!strcmp(c, "portdrain")) {
        /* A port query in the provider when the fence starts. The query
         * stays there until the fence is in its wait for calls in progress
         * (NVSNAP_IBV_WAITING_HOOK); the fence must not have returned
         * then, and must pass once the query returns. A fence that never
         * waits never signals, and the query is released only after 5 s. */
        up(0);
        fake_port_block(1);
        pthread_create(&t, NULL, query_port, NULL);
        int in = 0;
        for (int i = 0; i < 5000 && !(in = fake_port_in()); i++) usleep(1000);
        if (!in) { printf("query_never_entered=1\n"); return 9; }
        fence_rc = 99;
        pthread_create(&t2, NULL, fence_t, NULL);
        int waiting = 0;
        for (int i = 0; i < 5000 && !(waiting = __atomic_load_n(&in_drain_wait, __ATOMIC_SEQ_CST)); i++) usleep(1000);
        int returned_early = __atomic_load_n(&fence_rc, __ATOMIC_SEQ_CST) != 99;
        int inflight_seen = __atomic_load_n(&inflight, __ATOMIC_SEQ_CST);
        fake_port_block(0);
        pthread_join(t2, NULL);
        pthread_join(t, NULL);
        printf("fence=%d fence_waiting=%d returned_before_query=%d inflight_seen=%d\n", fence_rc, waiting,
               returned_early, inflight_seen);
        nvsnap_ibv_open();
        return 0;
    }
    if (!strcmp(c, "pdgate")) {
        /* A protection domain created while its registration waits. */
        up(0);
        pthread_mutex_lock(&omu);
        pthread_create(&t, NULL, alloc_pd, NULL);
        usleep(200000);
        printf("inflight_while_registering=%d\n", __atomic_load_n(&inflight, __ATOMIC_SEQ_CST));
        pthread_create(&t2, NULL, suspend_t, NULL);
        usleep(100000);
        pthread_mutex_unlock(&omu);
        pthread_join(t, NULL);
        pthread_join(t2, NULL);
        printf("suspend=%d live_pds=%d\n", sus_rc, fake_live_pds());
        return 0;
    }
    if (!strncmp(c, "badmarker", 9) || !strcmp(c, "flushfence") || !strcmp(c, "flushrelease") ||
        !strcmp(c, "flushdirect")) {
        up(1);
        struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
        struct ibv_recv_wr rw = { .wr_id = 722, .num_sge = 1, .sg_list = &sg }, *rb;
        if (qb->context->ops.post_recv(qb, &rw, &rb)) return 3;
        struct vqp *a = (struct vqp *)qa, *b = (struct vqp *)qb;
        int at = !strncmp(c, "badmarker", 9) ? c[9] - '0' : -1;
        int late = !strcmp(c, "flushrelease");
        if (late && nvsnap_ibv_fence(rep, sizeof(rep))) return 4;
        fake_drain(b->real, at);
        int rc = late || !strcmp(c, "flushdirect") ? nvsnap_ibv_suspend(rep, sizeof(rep)) :
                                                     nvsnap_ibv_fence(rep, sizeof(rep));
        nvsnap_ibv_open();
        printf("rc=%d doomed=%d held=%d markers=%d records=%d posted=%d\n", rc, nvsnap_ibv_doomed(),
               !!suspended, a->markers + b->markers, b->n_recvs, b->real ? fake_qp_receives(b->real) : -1);
        if (!suspended && rc < 0) {
            struct ibv_wc wc[8];
            int k = cq->context->ops.poll_cq(cq, 8, wc);
            int match = k == 1 && wc[0].wr_id == 722 && wc[0].qp_num == qb->qp_num &&
                        wc[0].status == (at < 0 ? IBV_WC_WR_FLUSH_ERR : IBV_WC_SUCCESS);
            printf("match=%d more=%d\n", match, cq->context->ops.poll_cq(cq, 8, wc));
        }
        return 0;
    }
    if (!strcmp(c, "markers")) {
        /* The second fence write cannot be posted: the first one's
         * completion must not reach NCCL. */
        up(1);
        fake_fail_marker(2);
        int r = nvsnap_ibv_fence(rep, sizeof(rep));
        struct ibv_wc wc[16];
        int k = 0, n = cq->context->ops.poll_cq(cq, 16, wc);
        for (int i = 0; i < n; i++) k += wc[i].wr_id == MARKER;
        int again = nvsnap_ibv_fence(rep, sizeof(rep));
        nvsnap_ibv_open();
        n = cq->context->ops.poll_cq(cq, 16, wc);
        for (int i = 0; i < n; i++) k += wc[i].wr_id == MARKER;
        printf("fence=%d fence_again=%d markers_to_nccl=%d\n", r, again, k);
        return 0;
    }
    if (!strcmp(c, "toldnone")) {
        /* An earlier "load" passed no bus IDs (an older tool), so the
         * process may run on other GPUs than its driver reports: the next
         * release cannot record the topology from the driver, and the
         * restore after it matches no device by position. */
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        fakes();
        if (nd != 2 || !ibv_open_device(l[0]) || !ibv_open_device(l[1])) return printf("setup\n"), 1;
        nvsnap_ibv_gpus(0, NULL);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        void (*nics)(const char *, const char *, int) = dlsym(real_lib, "fake_nics");
        nics("nicB", "nicA", 2);
        int r = nvsnap_ibv_restore(rep, sizeof(rep));
        printf("restore=%d\nreply: %s\n", r, rep);
        return 0;
    }
    if (!strcmp(c, "partialrel") || !strcmp(c, "unsorted") || !strcmp(c, "nameorder")) {
        /* Review of #3935. partialrel: NCCL uses only the pod's second rail
         * (fake1); at the release the other NIC is missing from the list
         * (a VF reset), so the release records fake1 alone; the restore has
         * two. unsorted: the replacement lists nicA (4a) before nicB (3a).
         * nameorder: no device has a PCI address (by name, mlx5_10 sorts
         * before mlx5_9). */
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        fakes();
        void (*nics)(const char *, const char *, int) = dlsym(real_lib, "fake_nics");
        if (!strcmp(c, "partialrel")) {
            if (nd != 2 || !ibv_open_device(l[1])) return printf("setup\n"), 1;
            nics("fake1", "fake0", 1);
        } else if (!strcmp(c, "nameorder")) {
            nics("mlx5_9", "mlx5_10", 2);
            l = ibv_get_device_list(&nd);
            if (!ibv_open_device(l[0]) || !ibv_open_device(l[1])) return printf("setup\n"), 1;
        } else if (!ibv_open_device(l[0]) || !ibv_open_device(l[1])) {
            return printf("setup\n"), 1;
        }
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (!strcmp(c, "partialrel")) nics("nicB", "nicA", 2);
        else if (!strcmp(c, "unsorted")) nics("nicA", "nicB", 2);
        else nics("mlx5_2", "mlx5_3", 2);
        int r = nvsnap_ibv_restore(rep, sizeof(rep));
        printf("restore=%d\nreply: %s\n", r, rep);
        return 0;
    }
    if (!strcmp(c, "attempts")) {
        /* CodeRabbit on #3935: what a restore attempt publishes for a used
         * port comes from one checked query, in this attempt, on the
         * device the context holds. Both NICs carry a queue pair at INIT on
         * port 1; NCCL also read port 2, which no queue pair uses. argv[2]:
         * rename: the first attempt opens fake0 on fake1 (by position) and
         * fails on nicC; then the two NICs swap names, so the name at
         * fake0's position is the other NIC. lid: the same first attempt,
         * then every LID changes. flap: each port is ACTIVE at its first
         * query and DOWN after, with a LID per answer. down: port 1 is DOWN,
         * by name. unusedeio: port 2 fails its query. oneguid: both NICs
         * report one node GUID. namelid, namedown: by name, the first
         * attempt opens fake0 and fails on fake1; then every LID changes,
         * or port 1 goes DOWN. zeroguid: the rename flow's first attempt,
         * then no device has a node GUID. oneguidretry: by position, both
         * NICs report one node GUID from the first attempt on, which
         * opens both and is refused, and so is the retry. nameoneguid: the
         * same, by name. leftover: by name, the first attempt fails on the
         * second queue pair's move to INIT. After a failed first attempt,
         * left= and fake_left= count what it left open (none).
         * closefail: the release cannot close fake0, which stays open; the
         * rollback's first attempt fails on fake1, and must leave fake0 as
         * it was (it did not open it). qdevfail: by name, the devices'
         * attributes (node GUID) cannot be read at the restore.
         * heldobjs: the release cannot close fake0 nor destroy its queue
         * pair (so not its queue, registration and domain either); the
         * rollback's first attempt fails on fake1, and must leave all of
         * fake0's as they were. leakundo<k>: the release cannot close
         * fake0; the first attempt creates objects on it and on fake1 and
         * fails on the second queue pair's move to INIT, and k fails one
         * destroy: q that queue pair's (the attempt's own), u the first
         * of the undo's queue pairs, k a completion queue's, m a
         * deregistration, p a protection domain's, c the close of fake1, 0
         * none; then retry= is a second attempt. logstall: leakundoq's
         * attempt on a thread, with stderr a full pipe. leakheld<k>: the release
         * cannot close fake0 nor free its completion queue and domain, so
         * no failure of the attempt's objects on fake0 cascades to them; k
         * fails one destroy: q fake0's queue pair's (its move to INIT
         * fails), u the undo's of that queue pair (fake1's fails its move
         * to INIT), m the undo's deregistration on fake0. heldoneguid: the release
         * cannot close fake0; both NICs report fake0's node GUID by the
         * load. allhelddown,
         * allheldlid: the release can close neither device; the load
         * opens nothing and creates every object again on both, as port 1
         * goes DOWN, or every LID changes. dupheld: the release cannot close
         * fake0; fake1 is gone and the list is nicZ, fake0 (fake1's
         * position is fake0's name), with no node GUIDs. In leftover,
         * heldobjs and leakundo* each device also has a registration.
         * qdev= and opens= count the last restore's ibv_query_device
         * calls and device opens. */
        const char *how = argc > 2 ? argv[2] : "";
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        fakes();
        fake_ports(2);  /* NCCL reads port 2 too (no queue pair uses it) */
        void (*nics)(const char *, const char *, int) = dlsym(real_lib, "fake_nics");
        void (*fopen_)(const char *) = dlsym(real_lib, "fake_fail_open");
        void (*knob)(int) = NULL;
        struct ibv_context *cx[2];
        int with_mr = !strcmp(how, "leftover") || !strcmp(how, "heldobjs") || !strncmp(how, "leakundo", 8) ||
                      !strncmp(how, "logstall", 8) ||
                      !strncmp(how, "leakheld", 8);
        static char mrbuf[2][4096];
        for (int d = 0; d < 2; d++) {
            cx[d] = nd == 2 ? ibv_open_device(l[d]) : NULL;
            struct ibv_pd *p2 = cx[d] ? ibv_alloc_pd(cx[d]) : NULL;
            if (with_mr && (!p2 || !ibv_reg_mr(p2, mrbuf[d], sizeof(mrbuf[d]), IBV_ACCESS_LOCAL_WRITE)))
                return printf("setup\n"), 1;
            struct ibv_cq *q2 = cx[d] ? ibv_create_cq(cx[d], 8, NULL, NULL, 0) : NULL;
            struct ibv_qp_init_attr ia = { .send_cq = q2, .recv_cq = q2, .qp_type = IBV_QPT_RC,
                                           .cap = { .max_send_wr = 4, .max_recv_wr = 4, .max_send_sge = 1, .max_recv_sge = 1 } };
            struct ibv_qp *qx = p2 && q2 ? ibv_create_qp(p2, &ia) : NULL;
            struct ibv_port_attr pa;
            struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1 };
            if (!qx || (ibv_query_port)(cx[d], 1, (struct _compat_ibv_port_attr *)&pa) ||
                (ibv_query_port)(cx[d], 2, (struct _compat_ibv_port_attr *)&pa) ||
                ibv_modify_qp(qx, &x, IBV_QP_STATE | IBV_QP_PORT))
                return printf("setup\n"), 1;
        }
        int held = !strcmp(how, "closefail") || !strcmp(how, "heldobjs") || !strncmp(how, "leakundo", 8) ||
                   !strncmp(how, "logstall", 8) ||
                   !strcmp(how, "dupheld") || !strncmp(how, "allheld", 7) || !strcmp(how, "heldoneguid") ||
                   !strncmp(how, "leakheld", 8);
        if (!strncmp(how, "leakheld", 8)) {
            ((void (*)(int))dlsym(real_lib, "fake_fail_destroy_cq"))(1);
            ((void (*)(int))dlsym(real_lib, "fake_fail_dealloc"))(1);
        }
        if (held) ((void (*)(int))dlsym(real_lib, "fake_fail_close"))(!strncmp(how, "allheld", 7) ? 2 : 1);
        if (!strcmp(how, "heldobjs")) {
            ((void (*)(int))dlsym(real_lib, "fake_fail_destroy"))(1);
            ((void (*)(int))dlsym(real_lib, "fake_fail_dereg"))(1);
        }
        if (!strcmp(how, "suspstallkcmp")) {
            /* Copies proven at open, then kcmp denied: the release's
             * file check (under omu) cannot prove them and logs so,
             * with stderr a full pipe nobody reads. */
            deny_kcmp();
            return stall_run(stall_suspend);
        }
        if (nvsnap_ibv_suspend(rep, sizeof(rep)) && !held) return printf("suspend: %s\n", rep), 1;
        fake_move();
        int r1 = 0;
        if (!strcmp(how, "heldobjs")) {
            fopen_("fake1");
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
        }
        if (!strncmp(how, "logstall", 8)) {
            if (!strcmp(how, "logstallkcmp") || !strcmp(how, "logstallpin")) deny_kcmp();
            /* leakundoq's attempt, on a thread, with stderr a full pipe
             * nobody reads: its undo logs a failed destroy. omu must be
             * free while that log write waits; the attempt replies once
             * the pipe is read. logstallpin: no failure injected, so the
             * only diagnostic under the restore is pin_files' (kcmp
             * denied). */
            if (strcmp(how, "logstallpin")) {
                ((void (*)(int))dlsym(real_lib, "fake_fail_init_after"))(1);
                ((void (*)(int))dlsym(real_lib, "fake_fail_destroy"))(1);
            }
            return stall_run(stall_restore);
        }
        if (!strncmp(how, "leakheld", 8)) {
            ((void (*)(int))dlsym(real_lib, "fake_fail_init_after"))(how[8] == 'q' ? 0 : 1);
            if (how[8] == 'q') ((void (*)(int))dlsym(real_lib, "fake_fail_destroy"))(1);
            if (how[8] == 'u') ((void (*)(int))dlsym(real_lib, "fake_fail_destroy_after"))(1);
            if (how[8] == 'm') ((void (*)(int))dlsym(real_lib, "fake_fail_dereg_after"))(1);  /* fake1's goes first */
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
            int r2 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("retry=%d\nretry_reply: %s\n", r2, rep);
            return 0;
        }
        if (!strncmp(how, "leakundo", 8)) {
            ((void (*)(int))dlsym(real_lib, "fake_fail_init_after"))(1);
            if (how[8] == 'q') ((void (*)(int))dlsym(real_lib, "fake_fail_destroy"))(1);
            if (how[8] == 'u') ((void (*)(int))dlsym(real_lib, "fake_fail_destroy_after"))(1);
            if (how[8] == 'k') ((void (*)(int))dlsym(real_lib, "fake_fail_destroy_cq"))(1);
            if (how[8] == 'p') ((void (*)(int))dlsym(real_lib, "fake_fail_dealloc"))(1);
            if (how[8] == 'm') ((void (*)(int))dlsym(real_lib, "fake_fail_dereg"))(1);
            if (how[8] == 'c') ((void (*)(int))dlsym(real_lib, "fake_fail_close"))(1);
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
            int r2 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("retry=%d\nretry_reply: %s\n", r2, rep);
            return 0;
        }
        if (!strcmp(how, "dupheld")) {
            nics("nicZ", "fake0", 2);
            ((void (*)(int))dlsym(real_lib, "fake_zero_guid"))(1);
        }
        if (!strcmp(how, "allheldlid")) ((void (*)(int))dlsym(real_lib, "fake_lid_add"))(7);
        if (!strcmp(how, "heldoneguid")) ((void (*)(int))dlsym(real_lib, "fake_one_guid"))(1);
        if (!strcmp(how, "closefail")) {
            fopen_("fake1");
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
        }
        if (!strcmp(how, "rename") || !strcmp(how, "lid") || !strcmp(how, "zeroguid")) {
            nics("fake1", "nicC", 2);
            fopen_("nicC");
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
            if (!strcmp(how, "rename")) nics("nicC", "fake1", 2);
            else if (!strcmp(how, "zeroguid")) ((void (*)(int))dlsym(real_lib, "fake_zero_guid"))(1);
            else ((void (*)(int))dlsym(real_lib, "fake_lid_add"))(7);
        }
        if (!strcmp(how, "namelid") || !strcmp(how, "namedown")) {
            fopen_("fake1");
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
            if (!strcmp(how, "namelid")) ((void (*)(int))dlsym(real_lib, "fake_lid_add"))(7);
        }
        if (!strcmp(how, "oneguidretry")) {
            nics("nicB", "nicA", 2);
            ((void (*)(int))dlsym(real_lib, "fake_one_guid"))(1);
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
        }
        if (!strcmp(how, "nameoneguid")) {
            ((void (*)(int))dlsym(real_lib, "fake_one_guid"))(1);
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
        }
        if (!strcmp(how, "leftover")) {
            ((void (*)(int))dlsym(real_lib, "fake_fail_init_after"))(1);
            r1 = nvsnap_ibv_restore(rep, sizeof(rep));
            printf("first=%d\nfirst_reply: %s\n", r1, rep);
        }
        if (r1) {
            /* What the failed attempt left: nothing, here or in the fake. */
            int lc = 0, lp = 0, lq = 0, lk = 0, lm = 0;
            for (int i = 0; i < n_ctxs; i++) lc += !!ctxs[i]->real;
            for (int i = 0; i < n_pds; i++) lp += !!pds[i]->real;
            for (int i = 0; i < n_qps; i++) lq += !!qps[i]->real;
            for (int i = 0; i < n_cqs; i++) lk += !!cqs[i]->real;
            for (int i = 0; i < n_mrs; i++) lm += !!mrs[i]->real;
            printf("left=%d,%d,%d,%d,%d fake_left=%d,%d,%d,%d,%d\n", lc, lp, lq, lk, lm,
                   ((int (*)(void))dlsym(real_lib, "fake_open_contexts"))(),
                   ((int (*)(void))dlsym(real_lib, "fake_live_pds"))(),
                   ((int (*)(void))dlsym(real_lib, "fake_live_qps"))(),
                   ((int (*)(void))dlsym(real_lib, "fake_live_cqs"))(),
                   ((int (*)(void))dlsym(real_lib, "fake_live_mrs"))());
        }
        if (!strcmp(how, "flap") || !strcmp(how, "oneguid") || !strcmp(how, "zeroopen")) nics("nicB", "nicA", 2);
        if (!strcmp(how, "zeroopen")) knob = dlsym(real_lib, "fake_zero_guid");
        if (!strcmp(how, "flap")) knob = dlsym(real_lib, "fake_port_flap");
        if (!strcmp(how, "down") || !strcmp(how, "namedown") || !strcmp(how, "allhelddown")) knob = dlsym(real_lib, "fake_port_state");
        if (!strcmp(how, "unusedeio")) knob = dlsym(real_lib, "fake_port_fail_only");
        if (!strcmp(how, "oneguid")) knob = dlsym(real_lib, "fake_one_guid");
        if (!strcmp(how, "qdevfail")) knob = dlsym(real_lib, "fake_qdev_fail");
        /* The LID a port has now, before any knob (flap counts queries). */
        struct ibv_port_attr now;
        struct ibv_device **l2 = R.get_device_list(&nd);
        struct ibv_context *any = l2 && nd ? R.open_device(l2[0]) : NULL;
        if (!any || R.query_port(any, 1, (struct _compat_ibv_port_attr *)&now)) return printf("setup2\n"), 1;
        R.close_device(any);
        if (knob)
            knob(!strcmp(how, "down") || !strcmp(how, "namedown") || !strcmp(how, "allhelddown") ? IBV_PORT_DOWN
                 : !strcmp(how, "unusedeio")                                                     ? 2
                                                                                                 : 1);
        int (*queries)(void) = dlsym(real_lib, "fake_port_queries"), (*qdevs)(void) = dlsym(real_lib, "fake_qdev_calls"),
            (*opens)(void) = dlsym(real_lib, "fake_opens");
        int q0 = queries(), d0 = qdevs(), o0 = opens();
        int r = nvsnap_ibv_restore(rep, sizeof(rep));
        int used_queries = queries() - q0, used_qdevs = qdevs() - d0, used_opens = opens() - o0;
        /* What the map would publish for each context's port 1. */
        int stale = 0, first = 0, nports = 0;
        for (int i = 0; i < n_ctxs; i++)
            for (int k = 0; k < ctxs[i]->n_ports; k++)
                if (ctxs[i]->ports[k].port == 1 && ctxs[i]->real) {
                    nports++;
                    stale += ctxs[i]->ports[k].cur_lid != now.lid;
                    first += ctxs[i]->ports[k].cur_lid == now.lid + 100;
                }
        printf("restore=%d port_queries=%d ports=%d lid_stale=%d lid_first=%d qdev=%d opens=%d\nreply: %s\n", r,
               used_queries, nports, stale, first, used_qdevs, used_opens, rep);
        return 0;
    }
    if (!strcmp(c, "posrollback")) {
        /* CodeRabbit on #3935: both NICs restored by position; the next
         * release is refused before anything is closed (a UD queue pair);
         * the port count then changes. The tool's rollback "load" reopens
         * nothing, so it must not fail on checks of contexts it did not
         * reopen. argv[2] "oneguid": both NICs report one node GUID by then
         * instead; "down": port 1 is DOWN by then instead. The rollback also rebuilds nothing (rebuilt= counts the
         * devices opened and protection domains allocated meanwhile). */
        const char *how = argc > 2 ? argv[2] : "";
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        fakes();
        void (*nics)(const char *, const char *, int) = dlsym(real_lib, "fake_nics");
        struct ibv_context *c0 = l[0] ? ibv_open_device(l[0]) : NULL, *c1 = l[1] ? ibv_open_device(l[1]) : NULL;
        if (!c0 || !c1) return printf("setup\n"), 1;
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        nics("nicB", "nicA", 2);
        int r1 = nvsnap_ibv_restore(rep, sizeof(rep));
        printf("restore1=%d\n", r1);
        if (r1) return printf("reply: %s\n", rep), 0;
        nvsnap_ibv_open();
        struct ibv_pd *p2 = ibv_alloc_pd(c0);
        struct ibv_cq *q2 = ibv_create_cq(c0, 8, NULL, NULL, 0);
        struct ibv_qp_init_attr ia = { .send_cq = q2, .recv_cq = q2, .qp_type = IBV_QPT_UD,
                                       .cap = { .max_send_wr = 1, .max_recv_wr = 1, .max_send_sge = 1, .max_recv_sge = 1 } };
        if (!p2 || !q2 || !ibv_create_qp(p2, &ia)) return printf("setup2\n"), 1;
        /* And an RC queue pair at INIT on port 1: a port in use. */
        struct ibv_qp_init_attr ra = ia;
        ra.qp_type = IBV_QPT_RC;
        struct ibv_qp *rq = ibv_create_qp(p2, &ra);
        struct ibv_qp_attr ix = { .qp_state = IBV_QPS_INIT, .port_num = 1 };
        if (!rq || ibv_modify_qp(rq, &ix, IBV_QP_STATE | IBV_QP_PORT)) return printf("setup3\n"), 1;
        int s2 = nvsnap_ibv_suspend(rep, sizeof(rep));
        if (!strcmp(how, "oneguid")) ((void (*)(int))dlsym(real_lib, "fake_one_guid"))(1);
        else if (!strcmp(how, "down")) ((void (*)(int))dlsym(real_lib, "fake_port_state"))(IBV_PORT_DOWN);
        else ((void (*)(int))dlsym(real_lib, "fake_ports"))(2);
        int (*opens)(void) = dlsym(real_lib, "fake_open_contexts"), (*pds_)(void) = dlsym(real_lib, "fake_live_pds");
        int o0 = opens(), p0 = pds_();
        int r2 = nvsnap_ibv_restore(rep, sizeof(rep));
        printf("suspend2=%d restore2=%d rebuilt=%d,%d\nreply: %s\n", s2, r2, opens() - o0, pds_() - p0, r2 ? rep : "");
        return 0;
    }
    if (!strcmp(c, "onefewer")) {
        /* Review: the release saw two NICs (fake0, fake1) and the process
         * opened only fake0; the replacement has one NIC (nicB). fake0's
         * position is below the new count, yet the allocation is smaller:
         * the restore must refuse, naming both counts. */
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        fakes();
        if (nd != 2 || !ibv_open_device(l[0])) return printf("setup\n"), 1;
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        void (*nics)(const char *, const char *, int) = dlsym(real_lib, "fake_nics");
        nics("nicB", "nicA", 1);
        int r = nvsnap_ibv_restore(rep, sizeof(rep));
        printf("restore=%d\nreply: %s\n", r, rep);
        return 0;
    }
    if (!strcmp(c, "manymoves")) {
        /* Eight devices open (four contexts on each NIC), all on NICs with
         * long names after the restore: the substitutions do not fit the
         * reply, and the ones left out are counted. */
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        fakes();
        for (int i = 0; i < 8; i++) ibv_open_device(l[i % 2]);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        void (*nics)(const char *, const char *, int) = dlsym(real_lib, "fake_nics");
        nics("nic_with_a_long_name_000000000000000000000000000000000000000a",
             "nic_with_a_long_name_000000000000000000000000000000000000000b", 2);
        static char big[1024];
        int r = nvsnap_ibv_restore(big, sizeof(big));
        printf("restore=%d\nreply: %s\n", r, big);
        return 0;
    }
    if (!strcmp(c, "lateconnect") || !strcmp(c, "latecollide")) {
        /* After a restore onto another node, NCCL connects two new queue
         * pairs itself, with the GID and LID it reads (the ones from before),
         * and writes into a buffer registered before the restore, with the
         * rkey it had. latecollide: the provider gives qc the number qa had
         * before the restore. */
        up(1);
        uint32_t old_qa = qa->qp_num;
        if (cycle()) return 1;
        if (!strcmp(c, "latecollide")) fake_next_qpn(old_qa);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia), *qd = ibv_create_qp(pd, &ia);
        if (!qc || !qd) return printf("create=0\n"), 0;
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 3, &gid);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        struct ibv_qp *pair[2][2] = { { qc, qd }, { qd, qc } };
        int mod = 0;
        for (int i = 0; i < 2; i++) {
            struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
            mod |= ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
            struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                     .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                  .grh = { .dgid = gid, .sgid_index = 3 } } };
            mod |= ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
            struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
            mod |= ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE);
        }
        memcpy(buf, "ping", 4);
        memset(buf + 32, 0, 4);
        struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
        struct ibv_send_wr w = { .wr_id = 9, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                 .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)buf + 32, mr->rkey } } }, *b;
        qc->context->ops.post_send(qc, &w, &b);
        struct ibv_wc wc[4];
        int n = cq->context->ops.poll_cq(cq, 4, wc);
        printf("create=1 modify=%d polled=%d status=%d landed=%d distinct=%d\n", mod, n, n == 1 ? (int)wc[0].status : -1,
               !memcmp(buf + 32, "ping", 4), qc->qp_num != old_qa && qc->qp_num != qb->qp_num && qc->qp_num != qd->qp_num);
        return 0;
    }
    if (!strcmp(c, "firstgid")) {
        /* In place: this process has the NIC open but had read no GID when
         * the exchange came; another process on the port (token 77) had
         * queue pair 4242 and rkey 424242, which peers translate to it.
         * This process then makes its first objects without reading its
         * GID through the library (only the provider's GID table can tell
         * the number is this NIC's), and the provider offers it those
         * numbers. */
        up(0);
        union ibv_gid gid;
        if (R.query_gid(((struct vctx *)ctx)->real, 1, 3, &gid)) return printf("no gid\n"), 1;  /* not through the library */
        char hex[33], path[] = "/tmp/ibvmapXXXXXX";
        hex16(&gid, hex);
        FILE *f = fdopen(mkstemp(path), "w");
        fprintf(f, "ibvp:%s:1 %s:1\nibvn:%s:77 1\nibvk:%s:424242 5\nibvq:%s:4242:77 6\n", hex, hex, hex, hex, hex);
        fclose(f);
        int r = nvsnap_ibv_connect(path, rep, sizeof(rep));
        unlink(path);
        if (r) return printf("connect: %s\n", rep), 1;
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 64, NULL, NULL, 0);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        fake_next_qpn(4242);
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        fake_next_rkey(424242);
        static char b3[64];
        struct ibv_mr *m3 = ibv_reg_mr(pd, b3, sizeof(b3), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        printf("qp=%d qpn_free=%d mr=%d rkey_free=%d\n", qc != NULL, qc && qc->qp_num != 4242, m3 != NULL, m3 && m3->rkey != 424242);
        return 0;
    }
    if (!strcmp(c, "dualport") || !strcmp(c, "aliases") || !strcmp(c, "scanfail") || !strcmp(c, "otherdev")) {
        /* As firstgid: nothing read through the library; another process
         * (token 77) had queue pair 4242 and rkey 424242 under old GID A,
         * and peers translate them to it. This process then makes its first
         * objects, and the provider offers it those numbers.
         * dualport: the NIC has two ports and A is port 2's address; this
         * process reads nothing of port 2 (argv[2] "port1": it queries
         * port 1 first).
         * aliases: A is on no NIC here; a first exchange maps it to this
         * NIC's port 1 address, a second one, kept beside it, to another
         * GID on no NIC here.
         * scanfail: A and its new GID are on no NIC here, but one entry of
         * port 2's GID table cannot be read: whether A is this NIC's
         * cannot be told.
         * otherdev (control): A maps to the other NIC's port 1 address,
         * not this one's: this process keeps both first numbers. */
        up(0);
        fake_ports(2);
        struct vctx *vc = (struct vctx *)ctx;
        union ibv_gid g1, g2, far1, far2;
        if (R.query_gid(vc->real, 1, 3, &g1) || R.query_gid(vc->real, 2, 3, &g2)) return printf("no gid\n"), 1;
        if (!memcmp(g1.raw, g2.raw, 16)) return printf("ports share a GID\n"), 1;
        memset(far1.raw, 0x55, 16), memset(far2.raw, 0x66, 16);
        int dual = !strcmp(c, "dualport"), alias = !strcmp(c, "aliases");
        if (!strcmp(c, "scanfail")) fake_gid_fail(2, 5);
        char a[33], b[33], path[] = "/tmp/ibvmapXXXXXX";
        union ibv_gid gother;
        if (!strcmp(c, "otherdev")) {
            int nd = 0;
            struct ibv_device **dl = R.get_device_list(&nd);
            struct ibv_context *o = NULL;
            for (int i = 0; dl && i < nd && !o; i++)
                if (strcmp(R.get_device_name(dl[i]), vc->dev.name)) o = R.open_device(dl[i]);
            if (!o || R.query_gid(o, 1, 3, &gother)) return printf("no other device\n"), 1;
            if (!memcmp(gother.raw, g1.raw, 16)) return printf("devices share a GID\n"), 1;
        }
        hex16(dual ? &g2 : &far1, a);
        hex16(dual ? &g2 : alias ? &g1 : !strcmp(c, "otherdev") ? &gother : &far1, b);
        FILE *f = fdopen(mkstemp(path), "w");
        fprintf(f, "ibvp:%s:1 %s:1\nibvn:%s:77 1\nibvk:%s:424242 5\nibvq:%s:4242:77 6\n", a, b, a, a, a);
        fclose(f);
        int r = nvsnap_ibv_connect(path, rep, sizeof(rep));
        unlink(path);
        if (r) return printf("connect: %s\n", rep), 1;
        if (alias) {
            char path2[] = "/tmp/ibvmapXXXXXX";
            hex16(&far2, b);
            f = fdopen(mkstemp(path2), "w");
            fprintf(f, "ibvp:%s:1 %s:1\nibvn:%s:78 0\n", a, b, a);
            fclose(f);
            r = nvsnap_ibv_connect(path2, rep, sizeof(rep));
            unlink(path2);
            if (r) return printf("connect: %s\n", rep), 1;
        }
        if (argc > 2 && !strcmp(argv[2], "port1")) {
            struct ibv_port_attr pa;
            (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        }
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 64, NULL, NULL, 0);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        fake_next_qpn(4242);
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        fake_next_rkey(424242);
        static char b3[64];
        struct ibv_mr *m3 = ibv_reg_mr(pd, b3, sizeof(b3), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        printf("qp=%d qpn_free=%d mr=%d rkey_free=%d\n", qc != NULL, qc && qc->qp_num != 4242, m3 != NULL, m3 && m3->rkey != 424242);
        return 0;
    }
    if (!strcmp(c, "lidrow")) {
        /* A pair NCCL connected by LID alone (no GRH), and a queue pair at
         * INIT on the same port. NCCL read GID index 1 before index 0, so
         * the exchange has index 1's rows (the INIT queue pair's, with no
         * queue pair row) before index 0's, with the same LID. The pair's
         * peers are under index 0's rows. */
        up(2);
        union ibv_gid g;
        ibv_query_gid(ctx, 1, 1, &g);
        ibv_query_gid(ctx, 1, 0, &g);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        qa = ibv_create_qp(pd, &ia), qb = ibv_create_qp(pd, &ia);
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        struct ibv_qp *pair[2][2] = { { qa, qb }, { qb, qa } };
        int mod = 0;
        for (int i = 0; i < 2; i++) {
            struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
            mod |= ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
            struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                     .ah_attr = { .is_global = 0, .dlid = pa.lid, .port_num = 1 } };
            mod |= ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
            struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
            mod |= ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE);
        }
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        mod |= ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        int r = cycle();
        memcpy(buf, "ping", 4);
        memset(buf + 32, 0, 4);
        struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
        struct ibv_send_wr w = { .wr_id = 9, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                 .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)buf + 32, mr->rkey } } }, *bw;
        int n = 0;
        struct ibv_wc wc[4];
        if (!r) {
            qa->context->ops.post_send(qa, &w, &bw);
            n = cq->context->ops.poll_cq(cq, 4, wc);
        }
        printf("setup=%d cycle=%d polled=%d status=%d landed=%d\n", mod, r, n, n == 1 ? (int)wc[0].status : -1,
               !memcmp(buf + 32, "ping", 4));
        return 0;
    }
    if (!strcmp(c, "samedev")) {
        /* Review: after a restore qa and mr keep their old numbers as
         * visible ones (the provider's are new). NCCL then opens the same
         * NIC again: a queue pair and a registration made in that second
         * context must not get those numbers, which peers already use for
         * qa and mr. */
        up(1);
        if (cycle()) return 1;
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        struct ibv_context *ctx2 = ibv_open_device(l[0]);
        struct ibv_pd *pd2 = ibv_alloc_pd(ctx2);
        struct ibv_cq *cq2 = ibv_create_cq(ctx2, 64, NULL, NULL, 0);
        struct ibv_qp_init_attr ia = { .send_cq = cq2, .recv_cq = cq2, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        uint32_t vq = qa->qp_num, vk = mr->rkey;
        int moved = ((struct vqp *)qa)->real->qp_num != vq && ((struct vmr *)mr)->real->rkey != vk;
        fake_next_qpn(vq);
        struct ibv_qp *q2 = ibv_create_qp(pd2, &ia);
        fake_next_rkey(vk);
        static char b2[64];
        struct ibv_mr *m2 = ibv_reg_mr(pd2, b2, sizeof(b2), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        printf("moved=%d qp=%d qpn_free=%d mr=%d rkey_free=%d\n", moved, q2 != NULL, q2 && q2->qp_num != vq, m2 != NULL,
               m2 && m2->rkey != vk);
        return 0;
    }
    if (!strcmp(c, "othercollide")) {
        /* Another process on this port (token 77) had queue pair 4242 and
         * rkey 424242 before the restore; the exchange says so. After it,
         * the provider offers this process those numbers: peers would
         * translate them to that process's objects. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 3, &gid);
        char hex[33], path[] = "/tmp/ibvmapXXXXXX";
        hex16(&gid, hex);
        FILE *f = fdopen(mkstemp(path), "w");
        nvsnap_ibv_map(f);
        fprintf(f, "ibvn:%s:77 1\nibvk:%s:424242 5\nibvq:%s:4242:77 6\n", hex, hex, hex);
        fclose(f);
        int r = nvsnap_ibv_connect(path, rep, sizeof(rep));
        unlink(path);
        if (r) return printf("connect: %s\n", rep), 1;
        nvsnap_ibv_open();
        /* "rollback": then a remap with an exchange it cannot read (a
         * rollback after the restore), which keeps the peer table. */
        if (argc > 2 && !strcmp(argv[2], "rollback"))
            printf("rollback=%d\n", nvsnap_ibv_connect("/nonexistent/ibvmap", rep, sizeof(rep)));
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        /* "strand": the rejected candidates cannot be destroyed; "enomem":
         * the provider fails the retry out of memory; "race": while the
         * rejected candidate is destroyed, after the retry's number passed
         * the check and before the object is recorded, a remap reserves
         * that number (race_gid, race_reserve). */
        /* "strandqp", "strandmr": only that one cannot be destroyed. */
        int strand = argc > 2 && !strncmp(argv[2], "strand", 6), enomem = argc > 2 && !strcmp(argv[2], "enomem");
        int strand_qp = strand && strcmp(argv[2], "strandmr"), strand_mr = strand && strcmp(argv[2], "strandqp");
        int race = argc > 2 && !strcmp(argv[2], "race");
        race_gid = gid;
        if (race) fake_on_release(race_reserve_qpn);
        if (strand_qp) fake_fail_destroy(1);
        if (enomem) fake_create_fail(1);
        fake_next_qpn(4242);
        errno = 0;
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        int qerr = errno;
        if (race) fake_on_release(race_reserve_rkey);
        if (strand_mr) fake_fail_dereg(1);
        if (enomem) fake_create_fail(1);
        fake_next_rkey(424242);
        static char b3[64];
        errno = 0;
        struct ibv_mr *m3 = ibv_reg_mr(pd, b3, sizeof(b3), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        int merr = errno;
        printf("qp=%d qpn_free=%d mr=%d rkey_free=%d\n", qc != NULL, qc && qc->qp_num != 4242, m3 != NULL, m3 && m3->rkey != 424242);
        if (race) printf("qp_reserved=%d mr_reserved=%d raced=%d\n", qc && qc->qp_num == race_q, m3 && m3->rkey == race_k,
                         race_q && race_k);
        if (enomem) printf("qp_errno=%s mr_errno=%s\n", qerr == ENOMEM ? "ENOMEM" : qerr == EAGAIN ? "EAGAIN" : "other",
                           merr == ENOMEM ? "ENOMEM" : merr == EAGAIN ? "EAGAIN" : "other");
        if (strand) {
            int f = nvsnap_ibv_fence(rep, sizeof(rep));
            printf("fence=%d\nfence_reply: %s\n", f, rep);
            nvsnap_ibv_open();
        }
        return 0;
    }
    if (!strcmp(c, "lazyblock")) {
        /* Review: after a restore NCCL connects a new queue pair from a GID
         * entry no queue pair used at the restore (index 4, stale): the
         * lookup asks the provider, which stalls. A fence meanwhile must
         * still time out its drain and answer, not wait on the lookup. */
        up(1);
        union ibv_gid g4;
        if (ibv_query_gid(ctx, 1, 4, &g4)) return printf("query 4 failed\n"), 1;
        if (cycle()) return 1;
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia), *qd = ibv_create_qp(pd, &ia);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        ibv_modify_qp(qd, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        rtr_qp = qc; rtr_dest = qd->qp_num;
        fake_gid_block(1);
        pthread_create(&t, NULL, rtr_t, NULL);
        for (int i = 0; i < 5000 && !fake_gid_in(); i++) usleep(1000);
        int in = fake_gid_in();
        fence_rc = 99;
        pthread_create(&t2, NULL, fence_t, NULL);
        int done = 0;
        for (int i = 0; i < 8000 && !(done = __atomic_load_n(&fence_rc, __ATOMIC_SEQ_CST) != 99); i++) usleep(1000);
        /* Counted as in flight: the fence timed its drain out (before the
         * provider let go), not answered as if no call were running. */
        printf("gid_in=%d fence_done=%d fence_rc=%d drain_timeout=%d\n", in, done, done ? fence_rc : 99,
               done && strstr(rep, "did not return in 2 s") != NULL);
        fflush(stdout);
        fake_gid_block(0);
        pthread_join(t2, NULL);
        pthread_join(t, NULL);
        nvsnap_ibv_open();
        return 0;
    }
    if (!strcmp(c, "rkeycollide")) {
        /* After a restore, the provider gives a new registration the rkey
         * the old one had before it: peers would take it for the old one. */
        up(1);
        uint32_t old = mr->rkey;
        if (cycle()) return 1;
        fake_next_rkey(old);
        static char b2[64];
        struct ibv_mr *m2 = ibv_reg_mr(pd, b2, sizeof(b2), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        printf("reg=%d distinct=%d real_ok=%d\n", m2 != NULL, m2 && m2->rkey != old, m2 && ((struct vmr *)m2)->real->rkey == m2->rkey);
        return 0;
    }
    if (!strcmp(c, "initpair") || !strcmp(c, "initonly") || !strcmp(c, "initlost")) {
        /* qc and qd were both at INIT at the capture (NCCL had not connected
         * them): neither is in a peer's reconnect. After the restore NCCL
         * connects them itself, each with the other's number from before.
         * initonly: no connected queue pair at all on the port, so nothing
         * else puts its port and key rows in the exchange. */
        int lost = !strcmp(c, "initlost");
        up(strcmp(c, "initonly") && !lost ? 1 : 2);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia), *qd = ibv_create_qp(pd, &ia);
        struct ibv_qp *pair[2][2] = { { qc, qd }, { qd, qc } };
        for (int i = 0; i < 2; i++) {
            struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
            ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        }
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 3, &gid);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        if (lost) {
            /* initlost: initonly, and with NCCL's calls still held, a second
             * remap whose exchange cannot be opened (nothing wants a peer):
             * it must fail and keep the table the first one published. */
            if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
            fake_move();
            if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
            if (reconnect()) return 1;
            int r = nvsnap_ibv_connect("/nonexistent/ibvmap", rep, sizeof(rep));
            printf("lost_connect=%d\n", r);
            nvsnap_ibv_open();
        } else if (cycle()) return 1;
        int mod = 0;
        for (int i = 0; i < 2; i++) {
            struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                     .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                  .grh = { .dgid = gid, .sgid_index = 3 } } };
            mod |= ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
            struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
            mod |= ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE);
        }
        memcpy(buf, "ping", 4);
        memset(buf + 32, 0, 4);
        struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
        struct ibv_send_wr w = { .wr_id = 9, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                 .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)buf + 32, mr->rkey } } }, *b;
        qc->context->ops.post_send(qc, &w, &b);
        struct ibv_wc wc[4];
        int n = cq->context->ops.poll_cq(cq, 4, wc);
        printf("modify=%d polled=%d status=%d landed=%d\n", mod, n, n == 1 ? (int)wc[0].status : -1,
               !memcmp(buf + 32, "ping", 4));
        return 0;
    }
    if (!strcmp(c, "twoctx")) {
        /* The NIC opened twice: ctx with NCCL's connected pair and a
         * registration, ctx2 with a registration of its own and a queue pair
         * at INIT. Both carry the same GID: the exchange must count every
         * key it sends under it, from either context. */
        up(1);
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        struct ibv_context *ctx2 = ibv_open_device(l[0]);
        union ibv_gid g2;
        ibv_query_gid(ctx2, 1, 3, &g2);
        if (getenv("PROBE_QPORT")) {  /* ctx2 reads the port too: both LIDs known */
            struct ibv_port_attr pa2;
            (ibv_query_port)(ctx2, 1, (struct _compat_ibv_port_attr *)&pa2);
        }
        struct ibv_pd *pd2 = ibv_alloc_pd(ctx2);
        static char b2[64];
        struct ibv_mr *m2 = ibv_reg_mr(pd2, b2, sizeof(b2), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        struct ibv_cq *cq2 = ibv_create_cq(ctx2, 64, NULL, NULL, 0);
        struct ibv_qp_init_attr ia = { .send_cq = cq2, .recv_cq = cq2, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *q2 = ibv_create_qp(pd2, &ia);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        int setup = !m2 || !q2 || ibv_modify_qp(q2, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (setup) return printf("setup=%d\n", setup), 0;
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        /* The rows this process sends under the GID both contexts carry:
         * its key count rows (their sum), and each key row, old -> new. */
        char hex[33], w1[160], w2[160], path[] = "/tmp/ibvmapXXXXXX";
        hex16(&g2, hex);
        FILE *f = fdopen(mkstemp(path), "w+");
        nvsnap_ibv_map(f);
        fflush(f);
        rewind(f);
        long count = 0;
        int counts = 0, keys = 0, key1 = 0, key2 = 0;
        while (fscanf(f, "%159s %159s", w1, w2) == 2) {
            if (strlen(w1) < 38 || strncmp(w1 + 5, hex, 32)) continue;
            if (!strncmp(w1, "ibvn:", 5)) counts++, count += strtol(w2, NULL, 10);
            if (strncmp(w1, "ibvk:", 5)) continue;
            unsigned long o = strtoul(w1 + 38, NULL, 10), nw = strtoul(w2, NULL, 10);
            keys++;
            key1 += o == mr->rkey && nw == ((struct vmr *)mr)->real->rkey;
            key2 += o == m2->rkey && nw == ((struct vmr *)m2)->real->rkey;
        }
        fclose(f);
        int r = nvsnap_ibv_connect(path, rep, sizeof(rep));
        unlink(path);
        if (r) printf("connect: %s\n", rep);
        else nvsnap_ibv_open();
        printf("setup=0 cycle=%d count=%ld counts=%d keys=%d key1=%d key2=%d\n", r, count, counts, keys, key1, key2);
        return 0;
    }
    if (!strcmp(c, "gidswap")) {
        /* Two GID entries in use on the port, index 3 (RoCE v2) and 4 (RoCE
         * v1); on the new node their types are the other way round, so the
         * restore maps 3 -> 4 and 4 -> 3. A connection NCCL makes after the
         * restore with each index from before gets the entry of its type. */
        int nd;
        ibv_get_device_list(&nd);
        fakes();
        fake_gid(4, 1 + IBV_GID_TYPE_ROCE_V1);
        up(1);
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 4, &gid);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qe = ibv_create_qp(pd, &ia), *qf = ibv_create_qp(pd, &ia);
        struct ibv_qp *pair[2][2] = { { qe, qf }, { qf, qe } };
        for (int i = 0; i < 2; i++) {
            struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
            ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
            struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                     .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                  .grh = { .dgid = gid, .sgid_index = 4 } } };
            ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
            struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
            ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE);
        }
        fake_gid(3, 1 + IBV_GID_TYPE_ROCE_V1);
        fake_gid(4, 1 + IBV_GID_TYPE_ROCE_V2);
        if (cycle()) return 1;
        int got[2];
        for (int s = 3; s <= 4; s++) {
            struct ibv_qp *q = ibv_create_qp(pd, &ia);
            struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
            ibv_modify_qp(q, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
            struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = qa->qp_num,
                                     .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                  .grh = { .dgid = gid, .sgid_index = s } } };
            ibv_modify_qp(q, &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
            got[s - 3] = fake_qp_sgid(((struct vqp *)q)->real);
        }
        printf("restored_a=%d restored_e=%d new_from_3=%d new_from_4=%d\n", fake_qp_sgid(((struct vqp *)qa)->real),
               fake_qp_sgid(((struct vqp *)qe)->real), got[0], got[1]);
        return 0;
    }
    if (!strcmp(c, "gidunused")) {
        /* NCCL read index 4 (IPv4, RoCE v1) but no queue pair used it at the
         * capture; queue pairs use index 3 (RoCE v2). On the new node:
         * "moved", the types swapped (3 v1, 4 v2): a connection made after
         * the restore with index 4 gets 3; "gone", 4 is RoCE v2 too and no
         * IPv4 RoCE v1 entry is left: the connection is refused. */
        int nd;
        ibv_get_device_list(&nd);
        fakes();
        fake_gid(4, 1 + IBV_GID_TYPE_ROCE_V1);
        up(1);
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 4, &gid);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        int gone = argc > 2 && !strcmp(argv[2], "gone");
        if (!gone) fake_gid(3, 1 + IBV_GID_TYPE_ROCE_V1);
        fake_gid(4, 1 + IBV_GID_TYPE_ROCE_V2);
        if (cycle()) return 1;
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *q = ibv_create_qp(pd, &ia);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(q, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = qa->qp_num,
                                 .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                              .grh = { .dgid = gid, .sgid_index = 4 } } };
        int r = ibv_modify_qp(q, &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
        printf("modify=%d sgid=%d state=%d\n", r, fake_qp_sgid(((struct vqp *)q)->real), fake_qp_state(((struct vqp *)q)->real));
        return 0;
    }
    if (!strcmp(c, "peeronly")) {
        /* This process had no queue pair at the capture (it connects
         * lazily), so the remap reconnects nothing; another process on the
         * port (token 77) sends its rows. how: "nocount", without its key
         * count row; "short", with a count of 2 and one key row; "ok", whole.
         * The peer table is published only from a whole exchange. */
        up(0);
        pd = ibv_alloc_pd(ctx);
        mr = ibv_reg_mr(pd, buf, sizeof(buf), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        const char *how = argc > 2 ? argv[2] : "ok";
        char hex[33], path[] = "/tmp/ibvmapXXXXXX";
        memset(hex, '5', 32), hex[32] = 0;
        FILE *f = fdopen(mkstemp(path), "w");
        fprintf(f, "ibvp:%s:7 %s:8\n", hex, hex);
        if (!strcmp(how, "short")) fprintf(f, "ibvn:%s:77 2\n", hex);
        else if (strcmp(how, "nocount")) fprintf(f, "ibvn:%s:77 1\n", hex);
        fprintf(f, "ibvk:%s:424242 5\nibvq:%s:4242:77 6\n", hex, hex);
        fclose(f);
        int r = nvsnap_ibv_connect(path, rep, sizeof(rep));
        unlink(path);
        printf("connect=%d\n", r);
        if (r) printf("connect: %s\n", rep);
        return 0;
    }
    if (!strcmp(c, "rtrfence") || !strcmp(c, "rtrgidfail")) {
        /* NCCL connects a new queue pair qc to qd with GID index 4, which
         * nothing has read yet. rtrfence: the move to RTR is in the provider
         * when a fence starts; once the fence has accepted, the address of
         * qc must be recorded (the exchange sends it). rtrgidfail: the GID
         * cannot be read after the move; the fence must refuse. */
        up(1);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia), *qd = ibv_create_qp(pd, &ia);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        ibv_modify_qp(qd, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        rtr_qp = qc; rtr_dest = qd->qp_num;
        struct vctx *vc = (struct vctx *)ctx;
        if (!strcmp(c, "rtrgidfail")) {
            fake_gid_fail(1, 4);  /* index 4 of port 1 cannot be read */
            rtr_t(NULL);
            int f = nvsnap_ibv_fence(rep, sizeof(rep));
            printf("modify=%d fence=%d\n", rtr_rc, f);
            printf("reply: %s\n", rep);
            nvsnap_ibv_open();
            return 0;
        }
        fake_modify_block(1);
        pthread_create(&t, NULL, rtr_t, NULL);
        /* Both orders must be seen (the test asserts them): the move in the
         * provider, then the fence waiting for it. Otherwise the address
         * could be recorded before the fence starts, and the case proves
         * nothing. */
        for (int i = 0; i < 5000 && !fake_modify_in(); i++) usleep(1000);
        int modify_in = fake_modify_in();
        fence_rc = 99;
        pthread_create(&t2, NULL, fence_t, NULL);
        for (int i = 0; modify_in && i < 5000 && !__atomic_load_n(&in_drain_wait, __ATOMIC_SEQ_CST); i++) usleep(1000);
        int drain_wait = __atomic_load_n(&in_drain_wait, __ATOMIC_SEQ_CST);
        printf("modify_in=%d drain_wait=%d\n", modify_in, drain_wait);
        fake_modify_block(0);
        pthread_join(t2, NULL);
        int cached = 0;
        pthread_mutex_lock(&omu);
        for (int i = 0; i < vc->n_gids; i++) cached |= vc->gids[i].port == 1 && vc->gids[i].index == 4;
        pthread_mutex_unlock(&omu);
        printf("fence=%d recorded=%d\n", fence_rc, cached);
        nvsnap_ibv_open();
        pthread_join(t, NULL);
        return 0;
    }
    if (!strcmp(c, "refusedestroy")) {
        /* The provider refuses each destroy once: the completion queue and
         * the protection domain while queue pairs use them, the queue pair
         * and the registration by a knob. Each object must stay tracked
         * (and the queue pair keep its receives), so NCCL can destroy it
         * later and a suspend still sees it; then every destroy succeeds. */
        up(1);
        struct ibv_recv_wr rw = { .wr_id = 5 }, *rb;
        qa->context->ops.post_recv(qa, &rw, &rb);
#define TRACKED(arr, n, o) ({ int f_ = 0; for (int i_ = 0; i_ < (n); i_++) f_ |= (void *)(arr)[i_] == (void *)(o); f_; })
        int rcq = ibv_destroy_cq(cq), rpd = ibv_dealloc_pd(pd);
        fake_fail_destroy(1); int rqp = ibv_destroy_qp(qa);
        fake_fail_dereg(1); int rmr = ibv_dereg_mr(mr);
        struct vqp *va = (struct vqp *)qa;
        int slot_kept = va->slot < 0 || __atomic_load_n(&qslots[va->slot / QCHUNK][va->slot % QCHUNK], __ATOMIC_SEQ_CST) == va;
        printf("refused=%d%d%d%d tracked=%d%d%d%d qp_slot=%d qp_receives=%d\n", rcq != 0, rpd != 0, rqp != 0, rmr != 0,
               TRACKED(cqs, n_cqs, cq), TRACKED(pds, n_pds, pd), TRACKED(qps, n_qps, qa), TRACKED(mrs, n_mrs, mr),
               slot_kept, va->n_recvs);
        fflush(stdout);
        /* One statement each: the operands of | are not sequenced, and a
         * completion queue or domain still in use is refused. */
        int again = ibv_destroy_qp(qa);
        again |= ibv_destroy_qp(qb);
        again |= ibv_dereg_mr(mr);
        again |= ibv_destroy_cq(cq);
        again |= ibv_dealloc_pd(pd);
        printf("again=%d left=%d%d%d%d\n", again, n_cqs, n_pds, n_qps, n_mrs);
        return 0;
    }
    if (!strcmp(c, "dupwrid")) {
        /* Receive A is outstanding as wr_id 7; the provider rejects receive
         * B, also wr_id 7 (an unknown key). A must stay recorded, B not. */
        up(1);
        struct ibv_sge sa = { (uintptr_t)buf, 4, mr->lkey }, sb = { (uintptr_t)buf + 32, 4, 0xdead };
        struct ibv_recv_wr a = { .wr_id = 7, .sg_list = &sa, .num_sge = 1 }, b = { .wr_id = 7, .sg_list = &sb, .num_sge = 1 }, *rb;
        struct vqp *q = (struct vqp *)qa;
        int n0 = q->n_recvs;
        qa->context->ops.post_recv(qa, &a, &rb);
        int rej = qa->context->ops.post_recv(qa, &b, &rb) != 0 && rb == &b;
        int kept_a = 0, kept_b = 0;
        for (int i = 0; i < q->n_recvs; i++)
            if (q->recvs[i].wr_id == 7) kept_a += q->recvs[i].sg[0].addr == sa.addr, kept_b += q->recvs[i].sg[0].addr == sb.addr;
        printf("rejected=%d added=%d kept_a=%d kept_b=%d\n", rej, q->n_recvs - n0, kept_a, kept_b);
        return 0;
    }
    if (!strcmp(c, "dupwridrace")) {
        /* Thread A posts receive A as wr_id 7 (a key the provider rejects)
         * and stays in the provider. Thread B posts receive B, also wr_id
         * 7, which completes; then A's post returns its error. Nothing may
         * stay recorded: B completed, A was never posted. */
        up(1);
        race_sa = (struct ibv_sge){ (uintptr_t)buf + 32, 4, 0xdead };
        race_sb = (struct ibv_sge){ (uintptr_t)buf, 4, mr->lkey };
        race_a = (struct ibv_recv_wr){ .wr_id = 7, .sg_list = &race_sa, .num_sge = 1 };
        race_b = (struct ibv_recv_wr){ .wr_id = 7, .sg_list = &race_sb, .num_sge = 1 };
        struct vqp *q = (struct vqp *)qa;
        int n0 = q->n_recvs;
        fake_recv_hold();
        pthread_create(&t, NULL, post_a, NULL);
        for (int i = 0; i < 5000 && !fake_recv_in(); i++) usleep(1000);
        int a_in = fake_recv_in();
        __atomic_store_n(&lock_watch, &q->rmu, __ATOMIC_SEQ_CST);
        pthread_create(&t2, NULL, post_b, NULL);
        /* B reaches the queue pair's receive lock while A is in the
         * provider and must wait there (A holds it across the provider
         * call): seen, not inferred from B being slow. */
        for (int i = 0; i < 5000 && !__atomic_load_n(&lock_contended, __ATOMIC_SEQ_CST) &&
                        __atomic_load_n(&race_rb, __ATOMIC_SEQ_CST) < 0; i++) usleep(1000);
        int b_waits = __atomic_load_n(&lock_contended, __ATOMIC_SEQ_CST) && __atomic_load_n(&race_rb, __ATOMIC_SEQ_CST) < 0;
        __atomic_store_n(&lock_watch, NULL, __ATOMIC_SEQ_CST);
        int b_first = __atomic_load_n(&race_rb, __ATOMIC_SEQ_CST) == 0;
        int done = b_first ? complete_one() : 0;
        fake_recv_go();
        pthread_join(t, NULL);
        pthread_join(t2, NULL);
        if (!b_first) done = complete_one();
        int left_b = 0;
        for (int i = 0; i < q->n_recvs; i++) left_b += q->recvs[i].sg[0].addr == race_sb.addr;
        printf("a_in=%d b_waits=%d a_rejected=%d b_posted=%d b_done_before_a=%d completed=%d records=%d left_b=%d provider=%d\n",
               a_in, b_waits, race_ra != 0, race_rb == 0, b_first, done, q->n_recvs - n0, left_b, fake_qp_receives(q->real));
        return 0;
    }
    if (!strcmp(c, "smallstack")) {
        /* 4,096 receives and 4,096 sends in one post each, from a 16 KiB
         * stack: before a checkpoint, then with keys translated (after a
         * restore). The fake holds 64 receives: it rejects the 65th on. */
        up(1);
        big_sg = (struct ibv_sge){ (uintptr_t)buf, 0, mr->lkey };
        for (int i = 0; i < BIG; i++) {
            big_r[i] = (struct ibv_recv_wr){ .wr_id = i, .next = i + 1 < BIG ? &big_r[i + 1] : NULL,
                                             .sg_list = &big_sg, .num_sge = 1 };
            big_s[i] = (struct ibv_send_wr){ .wr_id = i, .next = i + 1 < BIG ? &big_s[i + 1] : NULL, .sg_list = &big_sg,
                                             .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                             .wr = { .rdma = { (uintptr_t)buf, mr->rkey } } };
        }
        struct ibv_qp *on[2] = { qa, qb };
        for (int t = 0; t < 2; t++) {
            __atomic_store_n(&translated, t, __ATOMIC_SEQ_CST);
            int s0 = fake_sends();
            if (post_small_stack(on[t])) { printf("no 16 KiB thread\n"); return 1; }
            printf("t%d_recv_rc=%d t%d_recv_bad=%ld t%d_recorded=%d t%d_posted=%d t%d_send_rc=%d t%d_send_bad=%d t%d_sends=%d\n",
                   t, big_rr, t, big_rb ? (long)(big_rb - big_r) : -1L, t, ((struct vqp *)on[t])->n_recvs,
                   t, fake_qp_receives(((struct vqp *)on[t])->real), t, big_sr, t, big_sb != NULL, t, fake_sends() - s0);
        }
        return 0;
    }
    if (!strcmp(c, "nomem")) {
        /* The library cannot allocate: a post is refused whole, as a
         * provider refuses one (an error, bad_wr at the first request),
         * with nothing recorded or posted. */
        up(1);
        struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
        struct ibv_recv_wr rw[64];
        struct ibv_send_wr sw[64];
        for (int i = 0; i < 64; i++) {
            rw[i] = (struct ibv_recv_wr){ .wr_id = i, .next = i + 1 < 64 ? &rw[i + 1] : NULL, .sg_list = &sg, .num_sge = 1 };
            sw[i] = (struct ibv_send_wr){ .wr_id = i, .next = i + 1 < 64 ? &sw[i + 1] : NULL, .sg_list = &sg, .num_sge = 1,
                                          .opcode = IBV_WR_RDMA_WRITE, .wr = { .rdma = { (uintptr_t)buf, mr->rkey } } };
        }
        for (int t = 0; t < 2; t++) {
            struct ibv_recv_wr *rb = NULL;
            struct ibv_send_wr *sb = NULL;
            __atomic_store_n(&translated, t, __ATOMIC_SEQ_CST);
            int s0 = fake_sends();
            __atomic_store_n(&fail_alloc, 1, __ATOMIC_SEQ_CST);
            int rr = qa->context->ops.post_recv(qa, rw, &rb);
            int sr = t ? qa->context->ops.post_send(qa, sw, &sb) : ENOMEM;
            __atomic_store_n(&fail_alloc, 0, __ATOMIC_SEQ_CST);
            int sent_now = fake_sends() - s0;
            printf("t%d_recv_rc=%d t%d_recv_bad_first=%d t%d_recorded=%d t%d_posted=%d",
                   t, rr, t, rb == rw, t, ((struct vqp *)qa)->n_recvs, t, fake_qp_receives(((struct vqp *)qa)->real));
            if (t) printf(" t1_send_rc=%d t1_send_bad_first=%d t1_sends=%d", sr, sb == sw, sent_now);
            printf("\n");
        }
        return 0;
    }
    if (!strcmp(c, "failedwc")) {
        /* A send fails; its completion's opcode is a receive's, and its
         * wr_id that of a receive still outstanding on the queue pair. */
        up(1);
        fake_err_opcode(1);
        struct ibv_recv_wr rw = { .wr_id = 7 }, *rb;
        qa->context->ops.post_recv(qa, &rw, &rb);
        struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
        struct ibv_send_wr w = { .wr_id = 7, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                 .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { 1, 12345 } } }, *b;
        qa->context->ops.post_send(qa, &w, &b);
        struct ibv_wc wc[4];
        int n = cq->context->ops.poll_cq(cq, 4, wc);
        int fr = nvsnap_ibv_fence(rep, sizeof(rep));
        printf("polled=%d status_failed=%d receives_kept=%d fence=%d\n", n, n == 1 && wc[0].status != 0,
               ((struct vqp *)qa)->n_recvs, fr);
        return 0;
    }
    if (!strcmp(c, "events") || !strcmp(c, "events_noack")) {
        /* NCCL holds an event of a queue pair when the suspend starts. */
        int ack = !strcmp(c, "events");
        up(1);
        fake_raise_qp_event(((struct vqp *)qa)->real);
        pthread_create(&t, NULL, event_t, ack ? (void *)1 : NULL);
        for (int i = 0; i < 2000 && !__atomic_load_n(&got_event, __ATOMIC_SEQ_CST); i++) usleep(1000);
        double t0 = now();
        int r = nvsnap_ibv_suspend(rep, sizeof(rep));
        printf("event_shadow=%d suspend=%d took_ms=%d qps_destroyed=%d\n", ev.element.qp == qa, r,
               (int)((now() - t0) * 1000), ((struct vqp *)qa)->real == NULL);
        if (!ack) printf("reason=%s\n", strstr(rep, "acknowledged") ? "unacked" : "other");
        pthread_join(t, NULL);
        return 0;
    }
    if (!strcmp(c, "refused_load")) {
        /* The first release is refused before anything is destroyed (an
         * unacknowledged event): the contexts were never released and have
         * no recorded device name. The tool's rollback runs "load", which
         * must leave them as they are and succeed. */
        up(1);
        fake_raise_qp_event(((struct vqp *)qa)->real);
        pthread_create(&t, NULL, event_t, NULL);
        for (int i = 0; i < 2000 && !__atomic_load_n(&got_event, __ATOMIC_SEQ_CST); i++) usleep(1000);
        int r = nvsnap_ibv_suspend(rep, sizeof(rep));
        printf("suspend=%d qps_destroyed=%d\n", r, ((struct vqp *)qa)->real == NULL);
        struct ibv_context *real = ((struct vctx *)ctx)->real;
        char rrep[256] = "";
        int rr = nvsnap_ibv_restore(rrep, sizeof(rrep));
        for (char *q = rrep; *q; q++) if (*q == ' ') *q = '_';
        printf("restore=%d same_ctx=%d restore_reply=%s\n", rr, ((struct vctx *)ctx)->real == real, rrep);
        pthread_join(t, NULL);
        return 0;
    }
    if (!strcmp(c, "asyncgen")) {
        /* The wait outlives a suspend, restore and resume between its poll
         * and its read. */
        up(0);
        struct ibv_async_event e;
        int r = ibv_get_async_event(ctx, &e);
        printf("get=%d provider_reads=%d repolled=%d\n", r, fake_async_calls(), repolled);
        return 0;
    }
    if (!strcmp(c, "newkey")) {
        /* After a restore, a new registration's real lkey is the visible
         * lkey of an older one. */
        up(1);
        uint32_t old_visible = mr->lkey;
        if (cycle()) return 1;
        fake_next_lkey(old_visible);
        static char b2[64];
        struct ibv_mr *m2 = ibv_reg_mr(pd, b2, sizeof(b2), IBV_ACCESS_LOCAL_WRITE);
        struct vmr *v1 = (struct vmr *)mr, *v2 = (struct vmr *)m2;
        struct vctx *vc = (struct vctx *)ctx;
        printf("real_collides=%d old_ok=%d new_ok=%d distinct=%d\n", v2->real->lkey == old_visible,
               lkey_of(vc, mr->lkey) == v1->real->lkey, lkey_of(vc, m2->lkey) == v2->real->lkey, m2->lkey != mr->lkey);
        return 0;
    }
    if (!strcmp(c, "retry")) {
        /* The first restore fails moving a queue pair to INIT; the retry
         * must set it up again. */
        up(1);
        struct ibv_recv_wr rw = { .wr_id = 5 }, *rb;
        qa->context->ops.post_recv(qa, &rw, &rb);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        fake_fail_init(1);  /* the first queue pair's */
        int r1 = nvsnap_ibv_restore(rep, sizeof(rep));
        int r2 = nvsnap_ibv_restore(rep, sizeof(rep));
        struct vqp *b = (struct vqp *)qa;
        printf("first=%d retry=%d state_init=%d receives=%d\n", r1, r2,
               b->real && fake_qp_state(b->real) == IBV_QPS_INIT, b->real ? fake_qp_receives(b->real) : -1);
        return 0;
    }
    if (!strcmp(c, "remapretry")) {
        /* "connect" fails moving a queue pair to RTS; the retry goes on
         * from RTR instead of asking for RTR again. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        struct vqp *a = (struct vqp *)qa;
        a->attr[2].qp_state = IBV_QPS_RTR;  /* fails: RTR from RTR */
        int r1 = reconnect();
        a->attr[2].qp_state = IBV_QPS_RTS;
        int r2 = reconnect();
        printf("first=%d retry=%d state_rts=%d\n", r1, r2, fake_qp_state(a->real) == IBV_QPS_RTS);
        return 0;
    }
    if (!strcmp(c, "stalemap")) {
        /* A second restore whose exchange (argv[2]) lacks what a queue
         * pair needs: the first restore's numbers must not be used, and no
         * queue pair may move past INIT. */
        const char *how = argc > 2 ? argv[2] : "";
        up(1);
        if (cycle()) return 1;  /* the first restore, with every row */
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        /* qa's row: qb (connected after qa) lacks its peer, so a check
         * made queue pair by queue pair would already have moved qa. */
        /* dupq: a second row for qa's number gives qb's own: qb, qa's
         * peer, would be connected to itself. */
        int k = reconnect_edited(how, qa->qp_num, ((struct vqp *)qb)->real->qp_num);
        struct vqp *a = (struct vqp *)qa, *b = (struct vqp *)qb;
        int untouched = fake_qp_state(a->real) == IBV_QPS_INIT && fake_qp_state(b->real) == IBV_QPS_INIT;
        int ok = 0;
        if (!k) {
            nvsnap_ibv_open();
            send_t(NULL);
            struct ibv_wc wc[8];
            int n = cq->context->ops.poll_cq(cq, 8, wc);
            for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS;
        }
        printf("connect=%d untouched=%d completed=%d\n", k, untouched, ok);
        return 0;
    }
    if (!strcmp(c, "leakretry")) {
        /* Refused retries whose exchange outgrows a count table before its
         * malformed row: the memory in use must not grow with them. */
        up(1);
        if (cycle()) return 1;
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        int refused = reconnect_edited("growcount", qa->qp_num, 0) != 0;  /* warm up stdio and the tables */
        size_t before = mallinfo2().uordblks;
        for (int i = 0; i < 200; i++) refused += reconnect_edited("growcount", qa->qp_num, 0) != 0;
        size_t after = mallinfo2().uordblks;
        printf("refused=%d grew=%ld\n", refused, (long)after - (long)before);
        return 0;
    }
    if (!strcmp(c, "remapnorelease")) {
        /* A remap with nothing re-created (a rollback after a refused
         * fence: NCCL's calls run) leaves NCCL's mapping alone, whatever
         * the exchange says. */
        up(1);
        if (cycle()) return 1;
        int k = reconnect_edited("unreadable", 0, 0);
        send_t(NULL);
        struct ibv_wc wc[8];
        int ok = 0, n = cq->context->ops.poll_cq(cq, 8, wc);
        for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS;
        printf("connect=%d completed=%d\n", k, ok);
        return 0;
    }
    if (!strcmp(c, "reopenpending")) {
        /* qb's RTS fails, so it still needs connecting; a fence then fails
         * (reopen(), not nvsnap_ibv_open). NCCL's calls must stay held, and
         * qa keeps its record. A retry and an open then let them go. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        struct vqp *b = (struct vqp *)qb;
        b->attr[2].qp_state = IBV_QPS_RTR;  /* its RTS fails */
        int k1 = reconnect();
        b->attr[2].qp_state = IBV_QPS_RTS;
        fake_fail_marker(1);
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        int held = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST), rtr_a = ((struct vqp *)qa)->rtr.set;
        if (!held) return printf("first=%d fence=%d held_after_fence=0 rtr_a=%d\n", k1, f, rtr_a), 0;
        int k2 = reconnect();
        if (k2) return printf("retry failed\n"), 1;
        nvsnap_ibv_open();
        int held2 = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        printf("first=%d fence=%d held_after_fence=%d rtr_a=%d retry=%d held_after_open=%d\n", k1, f, held, rtr_a, k2, held2);
        return 0;
    }
    if (!strcmp(c, "refusedretry")) {
        /* The remap succeeds; a second remap of the same restore is refused
         * (its exchange lacks the key rows). The tables of the first stay:
         * after the open, a write with NCCL's keys lands. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        if (reconnect()) return 1;
        int k2 = reconnect_edited("nokeys", 0, 0);
        nvsnap_ibv_open();
        if (__atomic_load_n(&suspended, __ATOMIC_SEQ_CST)) return printf("held after the open\n"), 1;
        send_t(NULL);
        struct ibv_wc wc[8];
        int ok = 0, n = cq->context->ops.poll_cq(cq, 8, wc);
        for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS;
        printf("retry=%d completed=%d\n", k2, ok);
        return 0;
    }
    if (!strcmp(c, "stalertr")) {
        /* A restore and its remap finish, and NCCL is then let go by a
         * failed fence (reopen(), not nvsnap_ibv_open). A later remap with
         * nothing re-created (a rollback) must be the no-op it is after an
         * open, not refuse because this restore's records are still set. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        int k = reconnect();
        fake_fail_marker(1);
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        int held = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        int noop = nvsnap_ibv_connect(NULL, rep, sizeof(rep));
        if (noop) printf("connect: %s\n", rep);
        printf("connect=%d fence=%d held=%d rtr_a=%d noop=%d\n", k, f, held, ((struct vqp *)qa)->rtr.set, noop);
        return 0;
    }
    if (!strcmp(c, "paths")) {
        /* Review of #3935 (P3): only the port set at INIT is tracked.
         * argv[2]: "alt" sets an alternate path at RTR; "late" sets the
         * port again at RTS; "initinit" moves INIT to INIT without the
         * port; "ud" makes a UD queue pair (an address handle's only use). */
        const char *how = argc > 2 ? argv[2] : "";
        up(1);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = strcmp(how, "ud") ? IBV_QPT_RC : IBV_QPT_UD,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        if (!qc) return printf("created=0\n"), 0;
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 3, &gid);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        int e = ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (!strcmp(how, "initinit")) {
            struct ibv_qp_attr x2 = { .qp_state = IBV_QPS_INIT, .qp_access_flags = IBV_ACCESS_REMOTE_READ };
            e = e || ibv_modify_qp(qc, &x2, IBV_QP_STATE | IBV_QP_ACCESS_FLAGS);
            struct vqp *v = (struct vqp *)qc;
            printf("port_kept=%d access=%d\n", (v->mask[0] & IBV_QP_PORT) && v->attr[0].port_num == 1,
                   v->attr[0].qp_access_flags);
        }
        if (strcmp(how, "ud") && strcmp(how, "initinit")) {
            struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = qa->qp_num,
                                     .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                  .grh = { .dgid = gid, .sgid_index = 3 } },
                                     .alt_port_num = 1, .alt_ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                                         .grh = { .dgid = gid, .sgid_index = 3 } } };
            e = e || ibv_modify_qp(qc, &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN |
                                            (!strcmp(how, "alt") ? IBV_QP_ALT_PATH : 0));
            struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS, .port_num = 1 };
            e = e || ibv_modify_qp(qc, &z, IBV_QP_STATE);
            /* As SQD to SQD would (the fake has no SQD): the port alone. */
            if (!strcmp(how, "late")) e = e || ibv_modify_qp(qc, &z, IBV_QP_PORT);
        }
        int r = nvsnap_ibv_suspend(rep, sizeof(rep));
        printf("modify=%d suspend=%d\n", e, r);
        if (r) printf("suspend: %s\n", rep);
        return 0;
    }
    if (!strcmp(c, "midconnect")) {
        /* Captured mid-connect: qd is at RTS targeting qc, and qc is still
         * at INIT (NCCL had not connected it yet). qc sends no row, so the
         * remap refuses (a cold start). With a row for qc instead, the remap
         * reconnects qd, and NCCL then connects qc itself with qd's old
         * numbers, which ibv_modify_qp translates: qc's write lands. */
        up(1);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia), *qd = ibv_create_qp(pd, &ia);
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 3, &gid);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        ibv_modify_qp(qd, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = qc->qp_num,
                                 .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                              .grh = { .dgid = gid, .sgid_index = 3 } } };
        ibv_modify_qp(qd, &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
        struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
        ibv_modify_qp(qd, &z, IBV_QP_STATE);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        int refused = reconnect();
        char hex[33];
        hex16(&gid, hex);
        snprintf(add_row, sizeof(add_row), "ibvq:%s:%u:%u %u", hex, qc->qp_num, map_token, ((struct vqp *)qc)->real->qp_num);
        int alt = reconnect_edited("addrow", 0, 0);
        if (alt) return printf("refused=%d alt_connect=%d\n", refused, alt), 0;  /* held: no verbs call */
        nvsnap_ibv_open();
        /* NCCL connects qc as it would have: to qd's number and GID as qd
         * sent them before the capture. */
        struct ibv_qp_attr y2 = { .qp_state = IBV_QPS_RTR, .dest_qp_num = qd->qp_num,
                                  .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                               .grh = { .dgid = gid, .sgid_index = 3 } } };
        int nc = ibv_modify_qp(qc, &y2, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN) || ibv_modify_qp(qc, &z, IBV_QP_STATE);
        struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
        struct ibv_send_wr w = { .wr_id = 12, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                 .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)buf + 32, mr->rkey } } }, *b;
        qc->context->ops.post_send(qc, &w, &b);
        struct ibv_wc wc[8];
        int ok = 0, n = cq->context->ops.poll_cq(cq, 8, wc);
        for (int i = 0; i < n; i++) ok += wc[i].wr_id == 12 && wc[i].status == IBV_WC_SUCCESS;
        printf("refused=%d alt_connect=%d nccl_connect=%d alt_completed=%d\n", refused, alt, nc, ok);
        return 0;
    }
    if (!strcmp(c, "partialkeys")) {
        /* Two devices, each with two queue pairs connected to each other.
         * The first connect brings three to RTS and fails the last one's
         * RTS. The retry's exchange has only the second device's rows: it
         * must fail, not finish the last queue pair and let NCCL run with
         * the first device's peer keys gone. A retry with every row then
         * finishes it without moving the others again, and a write on the
         * first device lands. */
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        static char b2[2][64];
        struct ibv_context *cx[2];
        struct ibv_mr *m2[2];
        struct ibv_qp *q2[2][2];
        struct ibv_cq *c2[2];
        for (int d = 0; d < 2; d++) {
            cx[d] = ibv_open_device(l[d]);
            if (!d) fakes();
            struct ibv_pd *p2 = ibv_alloc_pd(cx[d]);
            m2[d] = ibv_reg_mr(p2, b2[d], sizeof(b2[d]), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
            c2[d] = ibv_create_cq(cx[d], 64, NULL, NULL, 0);
            struct ibv_qp_init_attr ia = { .send_cq = c2[d], .recv_cq = c2[d], .qp_type = IBV_QPT_RC,
                                           .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
            q2[d][0] = ibv_create_qp(p2, &ia), q2[d][1] = ibv_create_qp(p2, &ia);
            union ibv_gid gid;
            ibv_query_gid(cx[d], 1, 3, &gid);
            struct ibv_port_attr pa;
            (ibv_query_port)(cx[d], 1, (struct _compat_ibv_port_attr *)&pa);
            for (int i = 0; i < 2; i++) {
                struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
                ibv_modify_qp(q2[d][i], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
                struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = q2[d][!i]->qp_num,
                                         .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                                      .grh = { .dgid = gid, .sgid_index = 3 } } };
                ibv_modify_qp(q2[d][i], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
                struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
                ibv_modify_qp(q2[d][i], &z, IBV_QP_STATE);
            }
            if (!d) hex16(&gid, drop_gid);
        }
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        struct vqp *last = (struct vqp *)q2[1][1];
        last->attr[2].qp_state = IBV_QPS_RTR;  /* its RTS fails: RTR from RTR */
        int first = reconnect();
        last->attr[2].qp_state = IBV_QPS_RTS;
        int partial = reconnect_edited("nogid", 0, 0);
        nvsnap_ibv_open();
        int held = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        int full = reconnect();
        /* A failed remap leaves NCCL held: a send would wait for good. */
        if (full) return printf("first=%d partial=%d held_after_partial=%d full=%d\n", first, partial, held, full), 0;
        nvsnap_ibv_open();
        struct ibv_sge sg = { (uintptr_t)b2[0], 4, m2[0]->lkey };
        struct ibv_send_wr w = { .wr_id = 11, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                 .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)b2[0] + 32, m2[0]->rkey } } }, *b;
        q2[0][0]->context->ops.post_send(q2[0][0], &w, &b);
        struct ibv_wc wc[8];
        int ok = 0, n = c2[0]->context->ops.poll_cq(c2[0], 8, wc);
        for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS;
        printf("first=%d partial=%d held_after_partial=%d full=%d completed=%d\n", first, partial, held, full, ok);
        return 0;
    }
    if (!strcmp(c, "rtschanged")) {
        /* qa reaches RTS and qb's RTS fails; the retry's exchange gives qa's
         * peer (qb) another number. qa is connected to the old one: the
         * retry must fail. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        struct vqp *b = (struct vqp *)qb;
        b->attr[2].qp_state = IBV_QPS_RTR;
        int r1 = reconnect();
        b->attr[2].qp_state = IBV_QPS_RTS;
        int qa_rts = fake_qp_state(((struct vqp *)qa)->real) == IBV_QPS_RTS;
        int r2 = reconnect_edited(argc > 2 ? argv[2] : "bump", qb->qp_num, 0);
        printf("first=%d qa_rts=%d retry=%d was=%s now=%s\n", r1, qa_rts, r2, edit_was, edit_now);
        return 0;
    }
    if (!strcmp(c, "lateqp")) {
        /* qc is created and at INIT when the process is captured; NCCL
         * connects it itself after the restore. It is then connected: an
         * open without a release (a refused fence, a catch-up hold) lets
         * NCCL's calls go, and a remap with nothing re-created is a no-op. */
        up(1);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (cycle()) return 1;
        union ibv_gid gid;
        ibv_query_gid(ctx, 1, 3, &gid);
        struct ibv_port_attr pa;
        (ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa);
        struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = qa->qp_num,
                                 .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                              .grh = { .dgid = gid, .sgid_index = 3 } } };
        int r1 = ibv_modify_qp(qc, &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
        struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
        int r2 = ibv_modify_qp(qc, &z, IBV_QP_STATE);
        if (stop_calls(rep, sizeof(rep))) return printf("stop: %s\n", rep), 1;
        nvsnap_ibv_open();
        int held = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        int k = reconnect();
        printf("nccl_connect=%d held_after_open=%d remap=%d\n", r1 || r2, held, k);
        return 0;
    }
    if (!strcmp(c, "ambiggid")) {
        /* Review: entries 3 (qa and qb's, RoCE v2) and 4 (RoCE v1, read by
         * NCCL; qc at INIT may connect from it) hold the same GID. After
         * the restore they are found again at the addresses how says
         * ("agree": the same; "differ": entry 4 elsewhere). One old GID,
         * two addresses: no port row can be right for both. */
        up(1);
        fake_gid(4, 1 + IBV_GID_TYPE_ROCE_V1);
        union ibv_gid g3, g4;
        ibv_query_gid(ctx, 1, 3, &g3);
        ibv_query_gid(ctx, 1, 4, &g4);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        FILE *devnull = fopen("/dev/null", "w");
        nvsnap_ibv_map(devnull);  /* entry 4 is looked up again here (pending_gid) */
        fclose(devnull);
        struct vctx *vc = (struct vctx *)ctx;
        int found = 0;
        for (int i = 0; i < vc->n_gids; i++)
            if (vc->gids[i].port == 1 && vc->gids[i].index == 4 && !vc->gids[i].stale) {
                found = 1;
                if (argc > 2 && !strcmp(argv[2], "differ")) vc->gids[i].cur.raw[15] ^= 0x5a;
            }
        char *mb = NULL, w1[160], w2[160], hex3[33];
        size_t len = 0;
        FILE *f = open_memstream(&mb, &len);
        int lines = nvsnap_ibv_map(f);
        fclose(f);
        hex16(&g3, hex3);
        int ports = 0, off = 0, k;
        while (mb && sscanf(mb + off, "%159s %159s%n", w1, w2, &k) == 2)
            off += k, ports += !strncmp(w1, "ibvp:", 5) && !strncmp(w1 + 5, hex3, 32);
        free(mb);
        printf("same_old=%d entry4=%d map=%d ports=%d\n", !memcmp(&g3, &g4, 16), found, lines < 0 ? -1 : lines > 0, ports);
        return 0;
    }
    if (!strcmp(c, "mapnoav")) {
        /* qc is at INIT (no RTR address) at the capture, and NCCL read GID
         * index 0, which no connected queue pair uses. The exchange sends no
         * queue pair row for qc (no peer can be connected to it), but index
         * 0's port row, as qc may connect from it after the restore: with
         * the GID found again here (fresh0), not the one from before the
         * release. qa and qb's rows stay. */
        up(1);
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 8 } };
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        ibv_modify_qp(qc, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        union ibv_gid g0;
        ibv_query_gid(ctx, 1, 0, &g0);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return printf("restore: %s\n", rep), 1;
        char *buf = NULL, w1[160], w2[160], hex0[33];
        size_t len = 0;
        FILE *f = open_memstream(&buf, &len);
        nvsnap_ibv_map(f);
        fclose(f);
        hex16(&g0, hex0);
        struct vctx *vc = (struct vctx *)ctx;
        union ibv_gid now0;
        char hexnow0[33] = "";
        for (int i = 0; i < vc->n_gids; i++)  /* looked up again (not stale): what the provider has there now */
            if (vc->gids[i].port == 1 && vc->gids[i].index == 0 && !vc->gids[i].stale &&
                !R.query_gid(vc->real, 1, vc->gids[i].cur_index, &now0))
                hex16(&now0, hexnow0);
        int rows_qc = 0, port0 = 0, fresh0 = 0, rows_qa = 0, ports = 0, off = 0, k, ibvi0 = 0;
        char want[64];  /* qc's row under index 0: its visible number -> its re-created one */
        snprintf(want, sizeof(want), ":%u:", qc->qp_num);
        while (sscanf(buf + off, "%159s %159s%n", w1, w2, &k) == 2) {
            off += k;
            if (!strncmp(w1, "ibvi:", 5) && !strncmp(w1 + 5, hex0, 32) && !strncmp(w1 + 37, want, strlen(want)) &&
                strtoul(w2, NULL, 10) == ((struct vqp *)qc)->real->qp_num)
                ibvi0++;
            uint32_t q = !strncmp(w1, "ibvq:", 5) && strlen(w1) > 38 ? strtoul(w1 + 38, NULL, 10) : 0;
            rows_qc += q == qc->qp_num, rows_qa += q == qa->qp_num;
            if (!strncmp(w1, "ibvp:", 5) && !strncmp(w1 + 5, hex0, 32))
                port0++, fresh0 = hexnow0[0] && !strncmp(w2, hexnow0, 32);
            ports += !strncmp(w1, "ibvp:", 5);
        }
        free(buf);
        int k2 = reconnect();
        printf("rows_qc=%d port0=%d fresh0=%d rows_qa=%d ports=%d connect=%d moved0=%d ibvi0=%d\n", rows_qc, port0, fresh0,
               rows_qa, ports, k2, hexnow0[0] && strcmp(hex0, hexnow0) != 0, ibvi0);
        return 0;
    }
    if (!strcmp(c, "forktoken")) {
        /* A process that forks after its first exchange: the child sends
         * its key counts under a token of its own. */
        up(1);
        FILE *f = fopen("/dev/null", "w");
        nvsnap_ibv_map(f);
        uint32_t parent = map_token;
        int pfd[2];
        if (pipe(pfd)) return printf("pipe: %s\n", strerror(errno)), 1;
        pid_t ch = fork();
        if (ch < 0) return printf("fork: %s\n", strerror(errno)), 1;
        if (!ch) {
            close(pfd[0]);
            nvsnap_ibv_map(f);
            uint32_t t = map_token;
            _exit(write(pfd[1], &t, sizeof(t)) == (ssize_t)sizeof(t) ? 0 : 1);
        }
        close(pfd[1]);  /* the read below sees EOF if the child dies first */
        uint32_t child = 0;
        ssize_t got = read(pfd[0], &child, sizeof(child));
        close(pfd[0]);
        int st = 0;
        waitpid(ch, &st, 0);
        if (got != (ssize_t)sizeof(child) || !WIFEXITED(st) || WEXITSTATUS(st))
            return printf("child: read %zd byte(s), status %d\n", got, st), 1;
        nvsnap_ibv_map(f);
        printf("child_token_set=%d distinct=%d parent_kept=%d\n", child != 0, child != parent, map_token == parent);
        return 0;
    }
    if (!strcmp(c, "connectpass")) {
        /* A call passes through the gate (enter) while "connect" starts: it
         * waits for that call instead of refusing. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        __atomic_add_fetch(&inflight, 1, __ATOMIC_SEQ_CST);
        pthread_create(&t, NULL, leave_later, NULL);
        int k = reconnect();
        pthread_join(t, NULL);
        printf("connect=%d\n", k);
        return 0;
    }
    if (!strcmp(c, "openfresh")) {
        /* An open after the restore and before "connect": NCCL's calls
         * stay held while its queue pairs are not connected. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        nvsnap_ibv_open();
        int held = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        int k = reconnect();
        if (k) return printf("held_after_open=%d connect=%d\n", held, k), 0;  /* held: no verbs call */
        nvsnap_ibv_open();
        int held_after = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        send_t(NULL);
        struct ibv_wc wc[8];
        int ok = 0, n = cq->context->ops.poll_cq(cq, 8, wc);
        for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS;
        printf("held_after_open=%d connect=%d held_after_connect_open=%d completed=%d\n", held, k, held_after, ok);
        return 0;
    }
    if (!strcmp(c, "connectunheld")) {
        /* "connect" with NCCL's calls let go (reopen), or with a call in
         * progress (inflight): it must refuse and change nothing. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        __atomic_add_fetch(&inflight, 1, __ATOMIC_SEQ_CST);
        int k_inflight = reconnect();
        __atomic_sub_fetch(&inflight, 1, __ATOMIC_SEQ_CST);
        /* NCCL's calls let go some other way than reopen() (which keeps
         * them held while queue pairs need connecting). */
        __atomic_store_n(&suspended, 0, __ATOMIC_SEQ_CST);
        int k_open = reconnect();
        printf("connect_inflight=%d connect_open=%d untouched=%d\n", k_inflight, k_open,
               fake_qp_state(((struct vqp *)qa)->real) == IBV_QPS_INIT && fake_qp_state(((struct vqp *)qb)->real) == IBV_QPS_INIT);
        return 0;
    }
    if (!strcmp(c, "remapchanged")) {
        /* "connect" fails moving qa to RTS after its RTR; the retry's
         * exchange gives qa's peer another number. qa is connected to the
         * old one: the retry must fail, not finish qa from RTR. */
        up(1);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return 1;
        fake_move();
        if (nvsnap_ibv_restore(rep, sizeof(rep))) return 1;
        struct vqp *a = (struct vqp *)qa;
        a->attr[2].qp_state = IBV_QPS_RTR;  /* fails: RTR from RTR */
        int r1 = reconnect();
        a->attr[2].qp_state = IBV_QPS_RTS;
        /* "open": something asks NCCL's calls to run between the tries
         * (a hold, a gate opening); they must stay held. */
        if (argc > 2 && !strcmp(argv[2], "open")) nvsnap_ibv_open();
        int held = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        int r2 = reconnect_edited("bump", qb->qp_num, 0);
        printf("first=%d retry=%d still_rtr=%d held=%d\n", r1, r2, fake_qp_state(a->real) == IBV_QPS_RTR, held);
        return 0;
    }
    if (!strcmp(c, "fenceheld")) {
        /* After the fence, a send waits for the restore instead of going
         * out on a queue pair "release" destroys. */
        up(1);
        if (nvsnap_ibv_fence(rep, sizeof(rep))) return printf("fence: %s\n", rep), 1;
        pthread_create(&t, NULL, send_t, NULL);
        usleep(200000);
        int early = __atomic_load_n(&sent, __ATOMIC_SEQ_CST);
        if (cycle()) return 1;
        pthread_join(t, NULL);
        struct ibv_wc wc[8];
        int ok = 0, n = cq->context->ops.poll_cq(cq, 8, wc);
        for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS && wc[i].qp_num == qa->qp_num;
        printf("sent_before_release=%d sent_after_restore=%d completed=%d\n", early, sent, ok);
        /* A fence, then the process runs on without a release (the vote
         * said retry). */
        nvsnap_ibv_fence(rep, sizeof(rep));
        sent = 0;
        pthread_create(&t, NULL, send_t, NULL);
        nvsnap_ibv_open();
        pthread_join(t, NULL);
        printf("sent_after_open=%d\n", sent);
        /* After a release, opening does not let calls reach destroyed objects. */
        nvsnap_ibv_suspend(rep, sizeof(rep));
        nvsnap_ibv_open();
        printf("held_after_release=%d\n", !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST));
        return 0;
    }
    if (!strcmp(c, "sge5")) {
        up(1);
        struct ibv_sge sg[5] = { { (uintptr_t)buf, 4, mr->lkey } };
        for (int i = 1; i < 5; i++) sg[i] = sg[0];
        struct ibv_recv_wr rw = { .wr_id = 9, .sg_list = sg, .num_sge = 5 }, *rb;
        qb->context->ops.post_recv(qb, &rw, &rb);
        printf("fence=%d\n", nvsnap_ibv_fence(rep, sizeof(rep)));
        return 0;
    }
    if (!strcmp(c, "sge5nomem")) {
        /* A receive with five scatter entries the library refuses for want
         * of memory (nothing recorded or posted), then a valid one: the
         * refused one never reached the queue, so the fence goes on. */
        up(1);
        struct ibv_sge sg[5] = { { (uintptr_t)buf, 4, mr->lkey } };
        for (int i = 1; i < 5; i++) sg[i] = sg[0];
        struct ibv_recv_wr rw = { .wr_id = 9, .sg_list = sg, .num_sge = 5 }, ok = { .wr_id = 10, .sg_list = sg, .num_sge = 1 }, *rb;
        __atomic_store_n(&fail_alloc, 1, __ATOMIC_SEQ_CST);
        int r1 = qb->context->ops.post_recv(qb, &rw, &rb);
        __atomic_store_n(&fail_alloc, 0, __ATOMIC_SEQ_CST);
        int r2 = qb->context->ops.post_recv(qb, &ok, &rb);
        printf("refused=%d posted=%d fence=%d\n", r1 == ENOMEM, r2 == 0, nvsnap_ibv_fence(rep, sizeof(rep)));
        return 0;
    }
    if (!strcmp(c, "sge5full")) {
        /* The receive queue is full (the fake holds 64): the provider
         * rejects a five-entry receive. The 64 it accepted are fenced as
         * usual; the rejected one never reached the queue. */
        up(1);
        struct ibv_sge sg[5] = { { (uintptr_t)buf, 4, mr->lkey } };
        for (int i = 1; i < 5; i++) sg[i] = sg[0];
        struct ibv_recv_wr one = { .wr_id = 10, .sg_list = sg, .num_sge = 1 }, *rb;
        int acc = 0;
        for (int i = 0; i < 64; i++) acc += qb->context->ops.post_recv(qb, &one, &rb) == 0;
        struct ibv_recv_wr rw = { .wr_id = 9, .sg_list = sg, .num_sge = 5 };
        int rej = qb->context->ops.post_recv(qb, &rw, &rb) != 0 && rb == &rw;
        printf("accepted=%d rejected=%d fence=%d\n", acc, rej, nvsnap_ibv_fence(rep, sizeof(rep)));
        return 0;
    }
    if (!strcmp(c, "openrace")) {
        /* An open that has checked the doomed state, and not yet let the
         * calls go, when the release (state lock busy) dooms the process:
         * the calls must stay held for good, and a send must not go. */
        up(1);
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        __atomic_store_n(&open_pause, 1, __ATOMIC_SEQ_CST);
        pthread_create(&t, NULL, open_t, NULL);
        for (int i = 0; i < 5000 && !__atomic_load_n(&open_paused, __ATOMIC_SEQ_CST); i++) usleep(1000);
        int paused = __atomic_load_n(&open_paused, __ATOMIC_SEQ_CST);
        int (*doom)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "nvsnap_ibv_doom_if_fenced");
        int d = doom ? doom() : -1;
        __atomic_store_n(&open_go, 1, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        pthread_create(&t2, NULL, send_t, NULL);
        usleep(200000);  /* held: the send stays blocked */
        printf("fence=%d paused=%d doom=%d doomed=%d held=%d sent=%d\n", f, paused, d, nvsnap_ibv_doomed(),
               !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST), __atomic_load_n(&sent, __ATOMIC_SEQ_CST));
        return 0;  /* a held send stays blocked */
    }
    if (!strcmp(c, "doomiffenced") || !strcmp(c, "doomunfenced")) {
        /* gpushare's release could not run (its state lock busy): after a
         * fence NCCL's calls stay held for good; without one nothing
         * changes. */
        up(1);
        int f = !strcmp(c, "doomiffenced") ? nvsnap_ibv_fence(rep, sizeof(rep)) : 0;
        int (*doom)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "nvsnap_ibv_doom_if_fenced");
        int d = doom ? doom() : -1;
        nvsnap_ibv_open();
        printf("fence=%d doom=%d doomed=%d held_after_open=%d\n", f, d, nvsnap_ibv_doomed(),
               !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST));
        return 0;
    }
    if (!strcmp(c, "refusetimeout")) {
        /* After a fence, a thread caught between counting itself in and
         * seeing the gate closed (enter) keeps inflight up: the release's
         * wait for calls in progress times out. NCCL's calls must not be
         * let go even for a moment: a peer may be releasing. */
        up(1);
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        __atomic_add_fetch(&inflight, 1, __ATOMIC_SEQ_CST);
        int before = __atomic_load_n(&gate_opens, __ATOMIC_SEQ_CST);
        int s = nvsnap_ibv_suspend(rep, sizeof(rep));
        printf("fence=%d suspend=%d opens=%d held=%d timeout=%d\n", f, s, __atomic_load_n(&gate_opens, __ATOMIC_SEQ_CST) - before,
               !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST), strstr(rep, "did not return") != NULL);
        return 0;
    }
    if (!strcmp(c, "refusefenced") || !strcmp(c, "refuseunfenced")) {
        /* The release refuses (a queue pair with a failed completion),
         * after a fence that succeeded (its peers may be releasing now) or
         * with none before it. Then whatever would let the process run
         * again opens NCCL's verbs. */
        up(1);
        int f = !strcmp(c, "refusefenced") ? nvsnap_ibv_fence(rep, sizeof(rep)) : 0;
        ((struct vqp *)qa)->failed = 1;
        int s = nvsnap_ibv_suspend(rep, sizeof(rep));
        int after_refusal = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        nvsnap_ibv_open();
        int after_open = !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
        pthread_create(&t, NULL, send_t, NULL);
        /* Open: the send goes out, so wait for it (no time decides it).
         * Held: it must stay blocked; give it 200 ms to show otherwise. */
        if (!after_open) pthread_join(t, NULL);
        else usleep(200000);
        int (*doomed_q)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "nvsnap_ibv_doomed");
        printf("fence=%d suspend=%d held_after_refusal=%d held_after_open=%d sent=%d doomed=%d\n", f, s,
               after_refusal, after_open, __atomic_load_n(&sent, __ATOMIC_SEQ_CST), doomed_q ? doomed_q() : -1);
        return 0;  /* a held send stays blocked */
    }
    if (!strcmp(c, "closefail")) {
        /* The release destroys every object, then the device will not
         * close: it cannot be restored or released again. */
        up(1);
        fake_fail_close(1);
        int s = nvsnap_ibv_suspend(rep, sizeof(rep));
        nvsnap_ibv_open();
        printf("suspend=%d doomed=%d held=%d\n", s, nvsnap_ibv_doomed(), !!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST));
        return 0;
    }
    if (!strcmp(c, "destroyfail")) {
        /* The release cannot destroy one queue pair (qa); its peer (qb) is
         * destroyed. After the restore, qa must reach the new qb. */
        up(1);
        fake_fail_destroy(1);
        int s = nvsnap_ibv_suspend(rep, sizeof(rep));
        fake_move();
        int r = nvsnap_ibv_restore(rep, sizeof(rep));
        int k = r ? -1 : reconnect();
        nvsnap_ibv_open();
        int ok = 0;
        if (!k) {
            send_t(NULL);
            struct ibv_wc wc[8];
            int n = cq->context->ops.poll_cq(cq, 8, wc);
            for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS;
        }
        printf("suspend=%d restore=%d connect=%d completed=%d\n", s, r, k, ok);
        return 0;
    }
    if (!strcmp(c, "sge5drain")) {
        /* The receive is already in a verbs call (past the gate) when the
         * fence checks, and is recorded only while the fence waits for
         * that call to return. */
        up(1);
        enter();
        pthread_create(&t, NULL, fence_t, NULL);
        while (!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST)) usleep(1000);
        struct ibv_sge sg[5] = { { (uintptr_t)buf, 4, mr->lkey } };
        for (int i = 1; i < 5; i++) sg[i] = sg[0];
        struct ibv_recv_wr rw = { .wr_id = 9, .sg_list = sg, .num_sge = 5 };
        uint64_t first;
        pthread_mutex_lock(&((struct vqp *)qb)->rmu);
        recv_add((struct vqp *)qb, &rw, 1, &first);
        recv_wide(&rw, NULL);  /* as w_post_recv, once the provider accepted it */
        pthread_mutex_unlock(&((struct vqp *)qb)->rmu);
        leave();
        pthread_join(t, NULL);
        printf("fence=%d\n", fence_rc);
        return 0;
    }
    if (!strncmp(c, "roce_", 5)) {
        /* NCCL connected through index 3, IPv4 RoCE v2. On the node of the
         * restore, index 3 holds the same IPv4 address as RoCE v1, and
         * index 4 (roce_type) holds it as RoCE v2; roce_none has no RoCE v2
         * entry. roce_unknown: the provider could not tell the GID's type
         * when NCCL read it. roce_ib: an InfiniBand port, its table as it
         * was. PROBE_GIDEX_FAIL: the type query fails throughout;
         * PROBE_IB: the ports are InfiniBand. */
        int nd;
        ibv_get_device_list(&nd);
        fakes();
        if (getenv("PROBE_IB")) fake_ib(1);
        if (!strcmp(c, "roce_unknown") || getenv("PROBE_GIDEX_FAIL")) fake_gid_ex_fail(1);
        up(1);
        if (!getenv("PROBE_GIDEX_FAIL")) fake_gid_ex_fail(0);
        /* NCCL reads the port's table to choose an entry, empty ones too. */
        for (int i = 0; i < 24; i++) { union ibv_gid x; ibv_query_gid(ctx, 1, i, &x); }
        fake_gid_ex_fail(0);  /* the new node's provider reports types */
        if (strcmp(c, "roce_ib")) fake_gid(3, 1 + IBV_GID_TYPE_ROCE_V1);
        if (!strcmp(c, "roce_type")) fake_gid(4, 1 + IBV_GID_TYPE_ROCE_V2);
        if (nvsnap_ibv_suspend(rep, sizeof(rep))) return printf("suspend: %s\n", rep), 1;
        fake_move();
        int q0 = fake_gid_queries(), o0 = rv_opens;
        int r = nvsnap_ibv_restore(rep, sizeof(rep));
        printf("restore=%d restore_gid_queries=%d\n", r, fake_gid_queries() - q0);
        printf("opens=%d open_on_closed_number=%d restore_opens=%d\n", rv_opens, rv_open_closed, rv_opens - o0);
        if (r) {
            printf("restore_error=%s\n", strstr(rep, "did not report") ? "unknown" : strstr(rep, "no GID of") ? "nomatch" : "other");
            fprintf(stderr, "%s\n", rep);
            return 0;
        }
        if (reconnect()) return 1;
        nvsnap_ibv_open();
        send_t(NULL);
        struct ibv_wc wc[8];
        int n = cq->context->ops.poll_cq(cq, 8, wc), ok = 0;
        for (int i = 0; i < n; i++) ok += wc[i].wr_id == 11 && wc[i].status == IBV_WC_SUCCESS;
        printf("sgid_a=%d sgid_b=%d completed=%d\n", fake_qp_sgid(((struct vqp *)qa)->real),
               fake_qp_sgid(((struct vqp *)qb)->real), ok);
        return 0;
    }
    if (!strcmp(c, "noslot")) {
        up(0);
        pd = ibv_alloc_pd(ctx);
        cq = ibv_create_cq(ctx, 64, NULL, NULL, 0);
        n_qslots = 64 * QCHUNK;  /* every slot used */
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC };
        qa = ibv_create_qp(pd, &ia);
        printf("created=%d fence=%d\n", qa != NULL, nvsnap_ibv_fence(rep, sizeof(rep)));
        return 0;
    }
    if (!strcmp(c, "noeventfd")) {
        /* No descriptor left for the wake: the open fails, and leaves no
         * device open. */
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        int f = dup(0);
        close(f);
        struct rlimit rl;
        getrlimit(RLIMIT_NOFILE, &rl);
        rlim_t cur_lim = rl.rlim_cur;
        rl.rlim_cur = f;
        setrlimit(RLIMIT_NOFILE, &rl);
        errno = 0;
        struct ibv_context *x = ibv_open_device(l[0]);
        int e = errno;
        rl.rlim_cur = cur_lim;
        setrlimit(RLIMIT_NOFILE, &rl);
        printf("opened=%d errno_set=%d contexts=%d\n", x != NULL, e != 0, nvsnap_ibv_count());
        return 0;
    }
    if (!strcmp(c, "wakereuse")) {
        /* A documented limit (R1'): every eventfd the library added to the
         * app's table for a device NCCL opens is closed by the app and its
         * number reused for the write end of the app's own pipe (a double
         * close, then a pipe2). Reports whether a suspend's wake wrote
         * into, or NCCL's close of the device closed, the app's pipe. */
        char was[4096], now[4096];
        memset(was, 0, sizeof(was)), memset(now, 0, sizeof(now));
        for (int f = 0; f < 4096; f++) was[f] = fcntl(f, F_GETFD) >= 0;
        up(0);
        int rd[64], wr[64], n = 0;
        for (int f = 3; f < 4096 && n < 64; f++) {
            char p[64], l[64];
            snprintf(p, sizeof(p), "/proc/self/fd/%d", f);
            ssize_t k = readlink(p, l, sizeof(l) - 1);
            if (was[f] || k <= 0) continue;
            l[k] = 0;
            if (strcmp(l, "anon_inode:[eventfd]")) continue;
            int q[2];
            if (pipe2(q, O_CLOEXEC | O_NONBLOCK)) return 3;
            close(f);
            dup2(q[1], f);
            close(q[1]);
            rd[n] = q[0], wr[n++] = f;
        }
        int s = stop_calls(rep, sizeof(rep));
        reopen();
        int c2 = ibv_close_device(ctx);
        int written = 0, lost = 0;
        for (int i = 0; i < n; i++) {
            char b[64];
            written += read(rd[i], b, sizeof(b)) > 0;
            char p[64], l[64];
            snprintf(p, sizeof(p), "/proc/self/fd/%d", wr[i]);
            ssize_t k = readlink(p, l, sizeof(l) - 1);
            lost += k <= 0 || strncmp(l, "pipe:", 5);
        }
        printf("wakes_in_app_table=%d stop=%d close=%d written=%d app_files_lost=%d\n", n, s, c2, written, lost);
        return 0;
    }
    return 2;
}
"""


# A worker for the GPU tool's rollback: libnvsnap_gpushare preloaded (its
# control thread started by an import), libnvsnap_ibv loaded as NCCL loads
# it over the fake verbs, two of NCCL's queue pairs connected, and the
# first queue pair destroy set to fail. It prints "ready", lets
# nvsnap-gpu-suspend suspend it (the release fails and the tool rolls
# back: load, the verbs exchange, remap, resume), then, on a line on stdin,
# writes from the queue pair whose destroy failed to its peer, which the
# rollback re-created with a new number.
ROLLBACK = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <infiniband/verbs.h>
#include <stdio.h>
#include <string.h>
#include <sys/prctl.h>
#include <unistd.h>
#include <fcntl.h>
#include <signal.h>
#include <stdlib.h>

/* SIGUSR1 (LATE_SIG's lock): open LATE_PATH, an RDMA file made after
 * "release" answered; "closelate" closes it. */
static volatile sig_atomic_t late_fd = -1;
static int late_ack = -1;
static const char *late_path;
static void late(int s)
{
    (void)s;
    if (!late_path) return;
    late_fd = open(late_path, O_RDONLY);
    if (late_fd >= 0 && late_ack >= 0 && write(late_ack, "1", 1) != 1) _exit(1);
}

#define S(f) __typeof__(&f) p_##f = dlvsym(h, #f, "IBVERBS_1.1")

int main(int argc, char **argv)
{
    /* "clean": every destroy succeeds (no failure set up), and the tool
     * may freeze this process (ptrace; Yama scope 1 honours this). */
    int clean = argc > 1 && !strcmp(argv[1], "clean");
    if (clean) prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
    /* A driver lookup starts the library's control thread
     * (NVSNAP_GPUSHARE_CTL_ON_CUDA_USE=1): a process with NCCL's verbs and
     * no GPU memory of its own still takes part in the suspend. */
    void *cuda = dlopen("libcuda.so.1", RTLD_NOW);
    int (*gpa)(const char *, void **, int, unsigned long long, void *) = cuda ? dlsym(cuda, "cuGetProcAddress_v2") : NULL;
    void *fn = NULL;
    if (!gpa || gpa("cuInit", &fn, 12000, 0, NULL)) { printf("no driver\n"); return 2; }
    void *h = dlopen("libnvsnap_ibv.so", RTLD_NOW | RTLD_LOCAL);
    if (!h) { printf("dlopen %s\n", dlerror()); return 2; }
    struct ibv_device **(*getl)(int *) = dlvsym(h, "ibv_get_device_list", "IBVERBS_1.1");
    S(ibv_open_device); S(ibv_alloc_pd); S(ibv_create_cq); S(ibv_create_qp); S(ibv_modify_qp); S(ibv_query_gid);
    struct ibv_mr *(*regmr)(struct ibv_pd *, void *, size_t, int) = dlvsym(h, "ibv_reg_mr", "IBVERBS_1.1");
    int (*qport)(struct ibv_context *, uint8_t, struct ibv_port_attr *) = dlvsym(h, "ibv_query_port", "IBVERBS_1.1");
    int nd;
    struct ibv_device **l = getl(&nd);
    void *fake = dlopen("libibverbs.so.1", RTLD_NOW | RTLD_NOLOAD);  /* loaded by the library */
    void (*fail_destroy)(int) = fake ? (void (*)(int))dlsym(fake, "fake_fail_destroy") : NULL;
    if (!fail_destroy) { printf("no fake verbs\n"); return 2; }
    struct ibv_context *c = p_ibv_open_device(l[0]);
    struct ibv_pd *pd = p_ibv_alloc_pd(c);
    static char src[64], dst[64];
    struct ibv_mr *ms = regmr(pd, src, sizeof(src), 0), *md = regmr(pd, dst, sizeof(dst), 7);
    struct ibv_cq *cq = p_ibv_create_cq(c, 64, NULL, NULL, 0);
    struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                   .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 1 } };
    struct ibv_qp *a = p_ibv_create_qp(pd, &ia), *b = p_ibv_create_qp(pd, &ia);
    union ibv_gid gid;
    struct ibv_port_attr pa;
    p_ibv_query_gid(c, 1, 3, &gid);
    qport(c, 1, &pa);
    struct ibv_qp *pair[2][2] = { { a, b }, { b, a } };
    for (int i = 0; i < 2; i++) {
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        p_ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                 .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                              .grh = { .dgid = gid, .sgid_index = 3 } } };
        p_ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN);
        struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
        p_ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE);
    }
    if (!clean) fail_destroy(1);  /* a's */
    late_path = getenv("LATE_PATH");
    if (getenv("LATE_ACK")) late_ack = atoi(getenv("LATE_ACK"));
    struct sigaction sa = { .sa_handler = late, .sa_flags = SA_RESTART };
    sigaction(SIGUSR1, &sa, NULL);
    printf("ready\n");
    fflush(stdout);
    char line[16];
    int rounds = 0;
    /* Each line: NCCL writes from a to b with the numbers and keys it had. */
    while (fgets(line, sizeof(line), stdin)) {
        if (!strcmp(line, "closelate\n")) {
            if (late_fd >= 0) close(late_fd);
            late_fd = -1;
            printf("closed\n");
            fflush(stdout);
            continue;
        }
        if (!strcmp(line, "arm\n")) {  /* the next release fails again */
            fail_destroy(1);
            printf("armed\n");
            fflush(stdout);
            continue;
        }
        rounds++;
        memset(dst, 0, sizeof(dst));
        snprintf(src, sizeof(src), "rolled");
        struct ibv_sge sg = { (uintptr_t)src, 6, ms->lkey };
        struct ibv_send_wr w = { .wr_id = 5, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                                 .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)dst, md->rkey } } }, *wb;
        int posted = !a->context->ops.post_send(a, &w, &wb), ok = 0;
        struct ibv_wc wc[8];
        int got = posted ? cq->context->ops.poll_cq(cq, 8, wc) : 0;
        for (int i = 0; i < got; i++) ok += wc[i].wr_id == 5 && wc[i].status == IBV_WC_SUCCESS;
        printf("written=%d data=%s\n", ok, strncmp(dst, "rolled", 6) ? "wrong" : "ok");
        fflush(stdout);
    }
    return rounds ? 0 : 3;
}
"""


class Ibv(unittest.TestCase):
    @classmethod
    def pci_define(cls):
        # The GPUs' sysfs (/sys/bus/pci/devices) for the PCIe topology:
        # links nic_root makes.
        return '-DNVSNAP_IBV_PCI_DEVICES="%s"' % os.path.join(cls.tmp, "pci")

    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(IBV_INC, "infiniband/verbs.h")) or \
                not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc, infiniband/verbs.h (IBV_INC) and cuda.h (CUDA_INC)")
        cls.tmp = tempfile.mkdtemp()
        t = cls.tmp
        for name, text in (("fake.c", FAKE), ("fake.map", FAKE_MAP), ("app.c", APP)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        inc = ["-I", IBV_INC]
        cls.fake = os.path.join(t, "libibverbs.so.1")
        subprocess.run(["gcc", "-shared", "-fPIC", *inc, "-Wl,--version-script=" + os.path.join(t, "fake.map"),
                        "-o", cls.fake, os.path.join(t, "fake.c")], check=True)
        # The same verbs without _ibv_query_gid_ex (libibverbs before rdma-core 32).
        os.mkdir(os.path.join(t, "old"))
        with open(os.path.join(t, "old", "fake.map"), "w") as f:
            f.write("\n".join(l for l in FAKE_MAP.splitlines() if "IBVERBS_1.11" not in l))
        cls.fake_old = os.path.join(t, "old", "libibverbs.so.1")
        subprocess.run(["gcc", "-shared", "-fPIC", "-DNO_GID_EX", *inc,
                        "-Wl,--version-script=" + os.path.join(t, "old", "fake.map"),
                        "-o", cls.fake_old, os.path.join(t, "fake.c")], check=True)
        # The same verbs without ibv_query_device (a provider library that
        # opens devices but lacks the IBVERBS_1.1 symbol).
        os.mkdir(os.path.join(t, "noqdev"))
        with open(os.path.join(t, "noqdev", "fake.map"), "w") as f:
            f.write(FAKE_MAP.replace(" ibv_query_device;", ""))
        cls.fake_noqdev = os.path.join(t, "noqdev", "libibverbs.so.1")
        subprocess.run(["gcc", "-shared", "-fPIC", *inc, "-Wl,--version-script=" + os.path.join(t, "noqdev", "fake.map"),
                        "-o", cls.fake_noqdev, os.path.join(t, "fake.c")], check=True)
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-fvisibility=hidden", *inc,
                        "-I", CUDA_INC, cls.pci_define(), "-Wl,--version-script=" + os.path.join(SRC, "nvsnap_ibv.map"),
                        "-o", os.path.join(t, "libnvsnap_ibv.so"), os.path.join(SRC, "nvsnap_ibv.c"),
                        "-ldl", "-lpthread"], check=True)
        subprocess.run(["gcc", "-O2", "-Wall", "-Werror", *inc, "-o", os.path.join(t, "app"), os.path.join(t, "app.c"), "-ldl"], check=True)
        with open(os.path.join(t, "probe.c"), "w") as f:
            f.write(PROBE)
        with open(os.path.join(t, "cuda.c"), "w") as f:
            f.write(CUDA_STUB)
        with open(os.path.join(t, "rollback.c"), "w") as f:
            f.write(ROLLBACK)
        with open(os.path.join(t, "ckpt.c"), "w") as f:
            f.write(CKPT_STUB)
        with open(os.path.join(t, "gpus.c"), "w") as f:
            f.write(GPU_STUB)
        subprocess.run(["gcc", "-shared", "-fPIC", "-I", CUDA_INC, "-o", os.path.join(t, "libcuda.so.1"),
                        os.path.join(t, "cuda.c"), os.path.join(t, "ckpt.c"), os.path.join(t, "gpus.c")], check=True)
        os.chmod(os.path.join(t, "libcuda.so.1"), 0o755)  # the tool loads it only if others cannot write it
        subprocess.run(["gcc", "-O2", "-Wall", "-Werror", *inc, "-o", os.path.join(t, "rollback"),
                        os.path.join(t, "rollback.c"), "-ldl"],
                       check=True)
        # The library and the GPU tool, as the agent image builds them.
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-fpatchable-function-entry=4", "-fPIC", "-shared",
                        "-I", SRC, "-I", CUDA_INC, "-o", os.path.join(t, "libnvsnap_gpushare.so"),
                        os.path.join(SRC, "gpushare.c"), "-ldl", "-lpthread"], check=True)
        # The same library with this test's RDMA directory (R2's fence
        # sees a file opened there as a device file).
        os.makedirs(os.path.join(t, "rdma", "ib"))
        with open(os.path.join(t, "rdma", "ib", "uverbs9"), "wb") as f:
            f.write(b"\0" * 4096)
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-fpatchable-function-entry=4", "-fPIC", "-shared",
                        "-I", SRC, "-I", CUDA_INC, '-DGPUSHARE_RDMA_DIR="%s/"' % os.path.join(t, "rdma", "ib"),
                        "-o", os.path.join(t, "rdma", "libnvsnap_gpushare.so"), os.path.join(SRC, "gpushare.c"),
                        "-ldl", "-lpthread"], check=True)
        cls.tool = os.path.join(t, "nvsnap-gpu-suspend")
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, "-o", cls.tool,
                        os.environ.get("TOOL_SRC", os.path.join(SRC, "nvsnap-gpu-suspend.c")), "-ldl", "-lpthread"],
                       check=True)
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", *inc, "-I", CUDA_INC,
                        cls.pci_define(), "-I", SRC, "-rdynamic", "-o", os.path.join(t, "probe"), os.path.join(t, "probe.c"), "-ldl",
                        "-lpthread"],
                       check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_handover_never_runs_under_omu(self):
        # Invariant 12 (review of #4189): the release and the restore hand
        # verbs files to libnvsnap_gpushare (its keeper: a bounded wait,
        # a start, a log line) only after omu is released. The restore's
        # first handover blocks on a full stderr pipe; omu is free then.
        out = self.probe("keepomu")
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertEqual(out["suspend_under_omu"], "0", self.probe_stdout)
        self.assertNotEqual(out["restore_calls"], "0", self.probe_stdout)
        self.assertEqual(out["restore_under_omu"], "0", self.probe_stdout)
        self.assertEqual(out["blocked"], "1", self.probe_stdout)
        self.assertEqual(out["omu_free_while_blocked"], "1", self.probe_stdout)
        # the suspend's own call site delivers them: the device's two files
        # and the library's two copies of them (pins)
        self.assertEqual(out["suspend_drops"], "4", self.probe_stdout)

    def test_release_whose_close_fails_keeps_the_references(self):
        out = self.probe("suspclosefail")
        self.assertNotEqual(out["suspend"], "0", self.probe_stdout)
        self.assertIn("could_not_be_destroyed", out["reply"], self.probe_stdout)  # the provider's close failed
        # Only the library's two copies of the device's files (pins), which
        # the release closes in any case, are dropped; the device's own
        # files stay kept (kept_after).
        self.assertEqual(out["drops"], "2", self.probe_stdout)
        self.assertEqual(out["still_open"], "1", self.probe_stdout)
        self.assertEqual(out["kept_after"], "1", self.probe_stdout)

    def test_close_that_fails_keeps_the_references_of_the_open_files(self):
        # Review of #4181 (P3): the verbs files stay open when the close
        # fails, so libnvsnap_gpushare keeps its references to them.
        out = self.probe("devclosefail")
        self.assertEqual((out["opened"], out["close"]), ("1", str(errno.EBUSY)), self.probe_stdout)
        self.assertEqual(out["still_open"], "1", self.probe_stdout)
        self.assertEqual(out["kept_after"], "1", self.probe_stdout)

    def test_restore_on_another_nic(self):
        # The fake verbs, whatever NVSNAP_IBV_REAL_LIB the caller has.
        p = subprocess.run([os.path.join(self.tmp, "app"), os.path.join(self.tmp, "libnvsnap_ibv.so")],
                           capture_output=True, text=True, timeout=60,
                           env={**{k: v for k, v in os.environ.items() if k != "FAKE_UVERBS"},
                                "LD_LIBRARY_PATH": self.tmp, "NVSNAP_IBV_REAL_LIB": self.fake})
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        rounds = [dict(kv.split("=", 1) for kv in l.split() if "=" in kv) for l in p.stdout.splitlines()]
        for r in (0, 1):  # two checkpoints in a row
            sus = [x for x in rounds if x.get("round") == str(r) and "open_after_suspend" in x][0]
            self.assertEqual(sus["open_after_suspend"], "0", p.stdout)
            # Each open device's command and event files and the library's
            # copy of each, all of them even past max; none once closed.
            fd = [x for x in rounds if x.get("round") == str(r) and "fds" in x][0]
            self.assertEqual((fd["fds"], fd["fds_cut"], fd["fds_devnull"], fd["fds_after_suspend"]),
                             ("8", "8", "8", "0"), p.stdout)
        self.assertIn("same_numbers=1", p.stdout)  # two NICs, the same keys and queue pair numbers
        done = [x for x in rounds if "held" in x]
        self.assertEqual(len(done), 4, p.stdout + p.stderr)  # 2 rounds x 2 devices
        for d in done:
            self.assertEqual(d, {"held": "1", "wrote": "1", "recvd": "1", "bad": "0", "data": "ok"}, p.stdout + p.stderr)
        moved = [x for x in rounds if "lines" in x]
        self.assertGreaterEqual(int(moved[0]["lines"]), 10, p.stdout)  # per device: a port, 2 keys, 2 queue pairs

    def nic_root(self, extra=()):
        # sysfs for the NICs: the PCI order (1a, 2a, then 3a, 4a) is not the
        # names' order (nicA < nicB). Each NIC's "device" links into a PCIe
        # tree, as do the GPUs' links in <tmp>/pci (the library's
        # NVSNAP_IBV_PCI_DEVICES): every one under switch X ("flat"), or
        # under X and Y ("split": fake0, nicB and the GPU 1b on X; fake1,
        # nicA, nicC and the GPU 2b on Y). "swapped": split, but nicB on Y
        # and nicA on X.
        root = tempfile.mkdtemp(dir=self.tmp)
        sw = {"X": os.path.join(root, "devices", "pci0000:00", "0000:00:01.0", "0000:10:00.0"),
              "Y": os.path.join(root, "devices", "pci0000:00", "0000:00:02.0", "0000:20:00.0"),
              "Z": os.path.join(root, "devices", "pci0000:00", "0000:00:03.0", "0000:30:00.0")}
        place = dict.fromkeys(("fake0", "fake1", "nicB", "nicA", "nicC", "1b", "2b"), "X")
        if self.topo in ("split", "swapped"):
            place.update(fake1="Y", nicA="Y", nicC="Y", **{"2b": "Y"})
        if self.topo == "swapped":
            place.update(nicB="Y", nicA="X")
        # "zsame": the GPU 1b on Z, as far from every NIC; 2b on X with
        # fake0 and nicB; fake1 and nicA on Y. "zswapped": nicB on Y and
        # nicA on X, which only GPU 1 (2b) tells.
        if self.topo in ("zsame", "zswapped"):
            place.update(fake1="Y", nicA="Y", nicC="Y", **{"1b": "Z"})
        if self.topo == "zswapped":
            place.update(nicB="Y", nicA="X")
        for name, pci in (("fake0", "1a"), ("fake1", "2a"), ("nicB", "3a"), ("nicA", "4a"), ("nicC", "5a"), *extra):
            d = os.path.join(sw[place.get(name, "X")], "0000:%s:00.1" % pci)
            os.makedirs(d)
            os.mkdir(os.path.join(root, name))
            if name != self.no_pci and name not in self.no_pci_set:
                os.symlink(d, os.path.join(root, name, "device"))
        pci = os.path.join(self.tmp, "pci")
        os.makedirs(pci, exist_ok=True)
        for g in ("1b", "2b"):
            d = os.path.join(sw[place[g]], "0000:%s:00.0" % g)
            os.makedirs(d)
            link = os.path.join(pci, "0000:%s:00.0" % g)
            if os.path.lexists(link):
                os.unlink(link)
            os.symlink(d, link)
        return root

    no_pci = None  # a NIC whose sysfs "device" link is missing
    no_pci_set = ()  # NICs whose links are all missing
    topo = "flat"  # see nic_root

    def app(self, pod):
        return subprocess.run([os.path.join(self.tmp, "app"), os.path.join(self.tmp, "libnvsnap_ibv.so"), pod],
                              capture_output=True, text=True, timeout=60,
                              env=dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake,
                                       FAKE_NIC_ROOT=self.nic_root()))

    def test_restore_on_other_nic_names(self):
        # A pod given 2 of a node's NICs is replaced by one given another 2:
        # each device NCCL used opens on the one at its position, in PCI
        # order, and the writes with NCCL's old numbers and keys land. A
        # second checkpoint, in that pod, finds its devices by name.
        p = self.app("renamed")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s); fake0 on nicB, fake1 on nicA\n", p.stdout)
        self.assertIn("round=1 restored: ok re-created 4 queue pair(s)\n", p.stdout)
        done = [l for l in p.stdout.splitlines() if l.startswith("held=")]
        self.assertEqual(done, ["held=1 wrote=1 recvd=1 bad=0 data=ok"] * 4, p.stdout + p.stderr)

    def test_restore_without_the_pci_order_of_every_nic_fails(self):
        # nicA's PCI address cannot be read: its place among the others is
        # not known, so no device is matched by position.
        self.no_pci = "nicA"
        try:
            p = self.app("renamed")
        finally:
            self.no_pci = None
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and the PCI order of this process's devices is not "
                      "known (sysfs gave some an address and not others): cannot match it by position", p.stdout)

    def test_restore_ordered_by_name_after_a_release_ordered_by_pci_fails(self):
        # Review: the release ordered fake0 and fake1 by PCI address; none
        # of the replacement NICs has one, so their order here is by name
        # (nicA, nicB). The two orders are not comparable: matching by
        # position would put fake0 on nicA, whatever NIC that is. Before,
        # both counted as "known" and the restore went on.
        self.no_pci_set = ("nicA", "nicB")
        try:
            p = self.app("renamed")
        finally:
            self.no_pci_set = ()
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and this process's devices have no PCI address in "
                      "sysfs: cannot match it by position", p.stdout)

    def test_retried_restore_keeps_the_mapping_by_position(self):
        # fake0 is gone: fake0 -> fake1 and fake1 -> nicC by position. The
        # first attempt opens fake0 on fake1 and fails on nicC; the retry
        # must open fake1 on nicC, not on its own name (fake1, taken).
        p = self.app("kept")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device nicC is not here\n", p.stdout)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s); fake0 on fake1, fake1 on nicC\n", p.stdout)
        done = [l for l in p.stdout.splitlines() if l.startswith("held=")]
        self.assertEqual(done, ["held=1 wrote=1 recvd=1 bad=0 data=ok"] * 4, p.stdout + p.stderr)

    def test_retry_by_position_checks_a_device_an_earlier_attempt_opened_by_name(self):
        # Review of #3935: fake0, opened by name by the first attempt, is
        # matched by position at the retry: its ports are checked as those
        # of a device opened by position.
        p = self.app("nameretry")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device fake1 is not here\n", p.stdout)
        self.assertIn("restore: err RDMA device fake0 port 1 in place of fake0: not ACTIVE: cannot match it by position",
                      p.stdout)

    def test_retry_after_the_devices_changed_matches_them_again(self):
        # The first attempt opened fake0 on fake1 by position and failed: it
        # closed what it opened. fake0 is back for the retry, which starts
        # from the release and matches every device by name.
        p = self.app("returned")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device nicC is not here\n", p.stdout)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s)\n", p.stdout)
        done = [l for l in p.stdout.splitlines() if l.startswith("held=")]
        self.assertEqual(done, ["held=1 wrote=1 recvd=1 bad=0 data=ok"] * 4, p.stdout + p.stderr)

    # Review of #3935 (55bc6ab57): attempts are atomic. A failed one closes
    # every device it opened and frees every object it created, so a retry
    # runs the whole first-attempt path again (GIDs, ports, identity).

    def test_retry_by_name_picks_the_gids_of_a_device_the_failed_attempt_opened_again(self):
        p = self.app("namegidretry")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device fake1 is not here\n", p.stdout)
        done = [l for l in p.stdout.splitlines() if l.startswith("held=")]
        self.assertEqual(done, ["held=1 wrote=1 recvd=1 bad=0 data=ok"] * 4, p.stdout + p.stderr)

    def test_same_change_without_a_failed_attempt(self):
        # The control for the one above.
        p = self.app("namegidcontrol")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        done = [l for l in p.stdout.splitlines() if l.startswith("held=")]
        self.assertEqual(done, ["held=1 wrote=1 recvd=1 bad=0 data=ok"] * 4, p.stdout + p.stderr)

    def test_retry_by_position_picks_the_gids_of_a_device_the_failed_attempt_opened_again(self):
        p = self.app("keptmove")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device nicC is not here\n", p.stdout)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s); fake0 on fake1, fake1 on nicC\n", p.stdout)
        done = [l for l in p.stdout.splitlines() if l.startswith("held=")]
        self.assertEqual(done, ["held=1 wrote=1 recvd=1 bad=0 data=ok"] * 4, p.stdout + p.stderr)

    def test_retry_by_name_still_refuses_two_rails_on_one(self):
        out = self.probe("attempts", "nameoneguid")
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("first_reply: err RDMA devices fake0 and fake1 are both on ", self.probe_stdout)
        self.assertIn("\nreply: err RDMA devices fake0 and fake1 are both on ", self.probe_stdout)

    def test_failed_attempt_leaves_no_device_or_object_open(self):
        # By name, the second queue pair fails its move to INIT: both
        # devices were opened, and protection domains, registrations,
        # queues and the first queue pair created. All are gone after.
        out = self.probe("attempts", "leftover")
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertIn("first_reply: err queue pair ", self.probe_stdout)
        self.assertEqual((out["left"], out["fake_left"]), ("0,0,0,0,0", "0,0,0,0,0"), self.probe_stdout)
        self.assertEqual(out["restore"], "0", self.probe_stdout)

    def test_device_whose_node_guid_cannot_be_read_is_refused(self):
        # CodeRabbit on #3935 (DRm9i): each GUID is read once per attempt,
        # and a read that fails refuses rather than skip the comparison.
        out = self.probe("attempts", "qdevfail")
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("reply: err RDMA device fake0 on fake0: its node GUID cannot be read (ibv_query_device: "
                      "Input/output error): cannot check that no other device NCCL used is on it", self.probe_stdout)

    def test_a_library_without_ibv_query_device_refuses_instead_of_crashing(self):
        # CodeRabbit on #4188: the release called ibv_query_device through a
        # NULL pointer (only ibv_open_device is checked at load), after the
        # queue pairs were gone. Now the call reports ENOSYS: the release
        # completes and the restore refuses.
        out = self.probe("attempts", NVSNAP_IBV_REAL_LIB=self.fake_noqdev)
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("(ibv_query_device: Function not implemented)", self.probe_stdout)

    def test_failed_attempt_leaves_a_device_it_did_not_open(self):
        # The release could not close fake0: the rollback's failed attempt
        # closes only fake1's side (nothing opened), never fake0.
        out = self.probe("attempts", "closefail")
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertEqual((out["left"], out["fake_left"]), ("1,0,0,0,0", "1,0,0,0,0"), self.probe_stdout)
        self.assertEqual(out["restore"], "0", self.probe_stdout)

    def test_failed_attempt_leaves_every_object_it_did_not_create(self):
        # The release could not close fake0 nor destroy its queue pair, so
        # its queue, registration and domain stay too. The failed attempt
        # (fake1 cannot open) leaves each of them, here and in the fake.
        out = self.probe("attempts", "heldobjs")
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertIn("first_reply: err RDMA device fake1 is not here\n", self.probe_stdout)
        self.assertEqual((out["left"], out["fake_left"]), ("1,1,1,1,1", "1,1,1,1,1"), self.probe_stdout)
        self.assertEqual(out["restore"], "0", self.probe_stdout)

    def test_undo_that_cannot_destroy_or_close_refuses_every_later_load(self):
        # CodeRabbit on #3935 (DSLEZ): an object the undo cannot destroy on
        # a device the attempt did not open is leaked, and a retry would
        # create it again beside it. Any failed destroy, deregistration or
        # close in the undo makes every later load refuse.
        # leakheld: fake0's queue and domain stay from the release, so each
        # failure is the only one (no destroy of what uses it fails after).
        for how in ["leakundo" + k for k in "qukmpc"] + ["leakheld" + k for k in "qum"]:
            out = self.probe("attempts", how)
            self.assertNotEqual(out["first"], "0", self.probe_stdout)
            self.assertIn("first_reply: err queue pair ", self.probe_stdout)
            self.assertNotEqual(out["retry"], "0", how + "\n" + self.probe_stdout)
            self.assertIn("retry_reply: err an earlier restore attempt could not destroy or close all it created (see "
                          "the log): this process's RDMA objects are not known, so no restore is tried again\n",
                          self.probe_stdout)

    def test_restore_never_writes_its_log_while_holding_the_object_lock(self):
        # CodeRabbit on #3935 (DS8Tw): stderr is a full pipe nobody reads,
        # and the attempt's undo logs a failed destroy. The registry lock
        # is free while that write waits; the attempt replies once the
        # pipe is read.
        out = self.probe("attempts", "logstall")
        self.assertEqual((out["stalled"], out["omu_free"]), ("1", "1"), self.probe_stdout)
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertIn("first_reply: err queue pair ", self.probe_stdout)

    def test_restore_pin_files_never_logs_under_omu_when_kcmp_is_denied(self):
        # Review of #4188: pin_files (from #4132) logs with logf_ from inside
        # the restore, which holds omu. kcmp denied (RuntimeDefault seccomp)
        # makes every reopened device log "no proven copy".
        out = self.probe("attempts", "logstallkcmp")
        self.assertEqual((out["stalled"], out["omu_free"]), ("1", "1"), self.probe_stdout)
        # CodeRabbit on #4188: the case above also fails a destroy, whose
        # undo diagnostic could stall the write alone. Here pin_files'
        # diagnostic is the only one injected, and it is seen.
        out = self.probe("attempts", "logstallpin")
        self.assertEqual((out["stalled"], out["omu_free"], out["saw_pin"]), ("1", "1", "1"), self.probe_stdout)

    def test_release_never_logs_under_omu_when_kcmp_is_denied(self):
        # Review of #4188: the release's file check (foreign_files, under
        # omu) logs "fd-identity-unavailable" once when kcmp is denied
        # after the copies were proven at open.
        out = self.probe("attempts", "suspstallkcmp")
        self.assertEqual((out["stalled"], out["omu_free"]), ("1", "1"), self.probe_stdout)
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertIn("first_reply: err ", self.probe_stdout)
        self.assertIn("kcmp denied", self.probe_stdout)

    def test_every_holder_of_omu_releases_it_through_omu_unlock_log(self):
        # Invariant 12: logf_ queues on the thread holding omu only if
        # omu_lock marked it, and the queue is written only by
        # omu_unlock_log. Any other lock or unlock of omu would log to
        # stderr while holding it, or leave lines queued.
        with open(os.path.join(SRC, "nvsnap_ibv.c")) as f:
            src = f.read()
        self.assertEqual(len(re.findall(r"pthread_mutex_lock\(&omu\)", src)), 1)
        self.assertEqual(len(re.findall(r"pthread_mutex_unlock\(&omu\)", src)), 1)
        self.assertNotRegex(src, r"pthread_mutex_(timed|try)lock\(&omu|pthread_cond_\w*wait\([^)]*&omu")
        self.assertNotRegex(src, r"(?<!static void )\blog_write\((?!out, k\)|b, k\))")

    def test_undo_that_destroys_everything_lets_the_retry_load(self):
        out = self.probe("attempts", "leakundo0")
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertEqual(out["retry"], "0", self.probe_stdout)

    def test_load_that_opens_nothing_checks_the_ports_it_creates_objects_on(self):
        # The release could close neither device: the load opens nothing,
        # and creates every object again on both. Port 1 is DOWN now.
        out = self.probe("attempts", "allhelddown")
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("\nreply: err fake0 port 1: not ACTIVE\n", self.probe_stdout)

    def test_load_that_opens_nothing_publishes_the_lid_its_devices_have_now(self):
        out = self.probe("attempts", "allheldlid")
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertEqual((out["ports"], out["lid_stale"]), ("2", "0"), self.probe_stdout)

    def test_position_never_reopens_a_device_another_rail_holds(self):
        # CodeRabbit on #3935 (DSLES): the release could not close fake0,
        # which stays held; fake1 is gone, and the list is nicZ, fake0 (PCI
        # order): fake1's position is fake0's name now. No device has a
        # node GUID. fake0 is never opened a second time for fake1.
        out = self.probe("attempts", "dupheld", FAKE_NIC_ROOT=self.nic_root(extra=(("nicZ", "0a"),)))
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("\nreply: err RDMA devices fake0 and fake1 are both on fake0 now (one device name): two rails "
                      "on one NIC\n", self.probe_stdout)
        self.assertEqual(out["opens"], "0", self.probe_stdout)

    def test_device_the_release_could_not_close_is_compared_by_the_guid_read_at_its_open(self):
        # fake0 stays open (its close failed); fake1 reopens by name, and
        # now reports fake0's node GUID: one NIC.
        out = self.probe("attempts", "heldoneguid")
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("\nreply: err RDMA devices fake0 and fake1 are both on fake0 now (one node GUID): two rails on "
                      "one NIC\n", self.probe_stdout)

    def test_restore_reads_a_node_guid_only_for_a_device_it_opens(self):
        # CodeRabbit on #3935 (DSLEO): each GUID is read when its device is
        # opened, not by the duplicate check under the registry lock. The
        # retry opens fake1 alone (fake0 stayed open).
        out = self.probe("attempts", "closefail")
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertEqual(out["qdev"], "1", self.probe_stdout)

    def test_failed_open_by_position_leaves_no_device_open(self):
        out = self.probe("attempts", "lid", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertEqual((out["left"], out["fake_left"]), ("0,0,0,0,0", "0,0,0,0,0"), self.probe_stdout)

    def test_restore_reply_counts_the_substitutions_it_cannot_list(self):
        # The long-named NICs sit where fake0 and fake1 did (switch X, PCI
        # order a before b): the moves pass the topology check.
        long = "nic_with_a_long_name_000000000000000000000000000000000000000"
        out = self.probe("manymoves", FAKE_NIC_ROOT=self.nic_root(extra=((long + "a", "6a"), (long + "b", "7a"))))
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        m = re.search(r"(?m)^reply: ok re-created 0 queue pair\(s\); (.*), and (\d+) more$", self.probe_stdout)
        self.assertIsNotNone(m, self.probe_stdout)
        self.assertEqual(len(m.group(1).split(", ")) + int(m.group(2)), 8, self.probe_stdout)

    def test_restore_with_fewer_nics_fails(self):
        p = self.app("fewer")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and this process has 1 RDMA device(s) where it had 2",
                      p.stdout)

    def test_restore_on_a_smaller_allocation_fails_even_for_an_early_position(self):
        # Review: only fake0 (position 0) was open; one NIC is left, so
        # position 0 exists, but the allocation shrank from 2 to 1.
        out = self.probe("onefewer")
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("reply: err RDMA device fake0 is not here, and this process has 1 RDMA device(s) where it had 2",
                      self.probe_stdout)

    def test_partial_release_enumeration_then_superset_is_refused(self):
        # Review of #3935 (P2): the release recorded one device, the restore
        # has two. Only fewer devices refused; now any other count does.
        out = self.probe("partialrel", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("reply: err RDMA device fake1 is not here, and this process has 2 RDMA device(s) where it had 1",
                      self.probe_stdout)

    # CodeRabbit on #3935: one checked query per used port per attempt, on
    # the device the context holds.

    def test_retry_after_a_rename_matches_by_position_from_the_start(self):
        # The first attempt opened fake0 on fake1 (by position) and closed
        # it again; the names swap. The retry holds nothing: it opens each
        # device at its position (PCI order), whatever its name now.
        out = self.probe("attempts", "rename", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertEqual((out["left"], out["fake_left"]), ("0,0,0,0,0", "0,0,0,0,0"), self.probe_stdout)
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("\nreply: ok re-created 2 queue pair(s); fake0 on fake1, fake1 on nicC\n", self.probe_stdout)

    def test_retry_publishes_the_lid_a_kept_device_has_now(self):
        out = self.probe("attempts", "lid", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertEqual(out["ports"], "2", self.probe_stdout)
        self.assertEqual(out["lid_stale"], "0", self.probe_stdout)

    def test_state_and_lid_come_from_one_query(self):
        # ACTIVE at the first query, DOWN after: the LID published is the
        # one the ACTIVE answer gave, and each used port is queried once.
        out = self.probe("attempts", "flap", FAKE_NIC_ROOT=self.nic_root())
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertEqual(out["ports"], "2", self.probe_stdout)
        self.assertEqual(out["lid_first"], "2", self.probe_stdout)
        self.assertEqual(out["port_queries"], "2", self.probe_stdout)

    def test_retry_by_name_publishes_the_lid_a_kept_device_has_now(self):
        # Re-review of 0c86980c9 (P1): by name, a device an earlier attempt
        # opened was never queried again, and its old LID was published.
        out = self.probe("attempts", "namelid")
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertEqual(out["ports"], "2", self.probe_stdout)
        self.assertEqual(out["lid_stale"], "0", self.probe_stdout)

    def test_retry_by_name_checks_a_kept_devices_ports_again(self):
        out = self.probe("attempts", "namedown")
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("reply: err fake0 port 1: not ACTIVE", self.probe_stdout)

    def test_retry_by_position_on_devices_with_no_node_guid(self):
        # Review of #3935 (P3): no device is kept across attempts, so a node
        # GUID of 0 (some virtual functions) refuses nothing.
        out = self.probe("attempts", "zeroguid", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertEqual(out["restore"], "0", self.probe_stdout)

    def test_retry_that_keeps_every_device_still_refuses_two_rails_on_one(self):
        out = self.probe("attempts", "oneguidretry", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["first"], "0", self.probe_stdout)
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("reply: err RDMA devices fake0 and fake1 are both on ", self.probe_stdout)

    def test_device_with_no_node_guid_is_matched_by_position(self):
        # Review of #3935 (P3): the first attempt by position on devices
        # with a node GUID of 0 opens them (the cold fallback was refused).
        out = self.probe("attempts", "zeroopen", FAKE_NIC_ROOT=self.nic_root())
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("\nreply: ok re-created 2 queue pair(s); fake0 on nicB, fake1 on nicA\n", self.probe_stdout)

    def test_used_port_down_is_refused_by_name_too(self):
        out = self.probe("attempts", "down")
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("reply: err fake0 port 1: not ACTIVE", self.probe_stdout)

    def test_an_unused_port_that_fails_its_query_does_not_fail_the_load(self):
        out = self.probe("attempts", "unusedeio")
        self.assertEqual(out["restore"], "0", self.probe_stdout)
        self.assertEqual(out["lid_stale"], "0", self.probe_stdout)

    def test_two_rails_on_one_device_are_refused(self):
        out = self.probe("attempts", "oneguid", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("reply: err RDMA devices fake0 and fake1 are both on ", self.probe_stdout)

    def test_rollback_load_after_a_positional_restore_checks_nothing_it_did_not_reopen(self):
        # CodeRabbit on #3935: a refused release closes nothing; its
        # rollback "load" must not fail on the devices a positional restore
        # opened earlier (here: their port count changed since).
        out = self.probe("posrollback", FAKE_NIC_ROOT=self.nic_root())
        self.assertEqual(out["restore1"], "0", self.probe_stdout)
        self.assertEqual((out["suspend2"], out["restore2"], out["rebuilt"]), ("-1", "0", "0,0"), self.probe_stdout)

    def test_rollback_load_checks_no_port_of_a_device_it_creates_nothing_on(self):
        # The rollback load of a refused release creates nothing: a port
        # DOWN by then is NCCL's to see, not a reason to fail the rollback.
        out = self.probe("posrollback", "down", FAKE_NIC_ROOT=self.nic_root())
        self.assertEqual((out["suspend2"], out["restore2"], out["rebuilt"]), ("-1", "0", "0,0"), self.probe_stdout)

    def test_rollback_load_compares_no_devices_it_did_not_reopen(self):
        # Review of #3935 (55bc6ab57): the rollback load stays, and
        # rebuilds nothing; the duplicate check runs only for an attempt
        # that opened a device.
        out = self.probe("posrollback", "oneguid", FAKE_NIC_ROOT=self.nic_root())
        self.assertEqual(out["restore1"], "0", self.probe_stdout)
        self.assertEqual((out["suspend2"], out["restore2"], out["rebuilt"]), ("-1", "0", "0,0"), self.probe_stdout)

    def test_positions_follow_pci_order_not_list_order(self):
        # Review of #3935 (P3): the replacement lists nicA (4a) before nicB.
        self.probe("unsorted", FAKE_NIC_ROOT=self.nic_root())
        self.assertIn("fake0 on nicB, fake1 on nicA", self.probe_stdout)

    def test_release_after_a_load_without_bus_ids_does_not_read_the_driver(self):
        # Review of #3935 (P2-a): after a "load", the driver reports the
        # captured GPUs' bus IDs; a release must not record the topology
        # from them.
        out = self.probe("toldnone", FAKE_NIC_ROOT=self.nic_root())
        self.assertEqual(out["restore"], "-1", self.probe_stdout)
        self.assertIn("reply: err RDMA device fake0 is not here, and the PCIe topology of the checkpoint's GPUs and RDMA "
                      "devices could not be read: cannot match it by position", self.probe_stdout)

    def test_name_order_without_pci_is_refused(self):
        # Review of #3935 (P2): with no PCI address anywhere, positions
        # were by name (mlx5_10 before mlx5_9). A name order is never
        # identity.
        out = self.probe("nameorder", FAKE_NIC_ROOT=self.nic_root())
        self.assertNotEqual(out["restore"], "0", self.probe_stdout)
        self.assertIn("have no PCI address in sysfs: cannot match it by position", self.probe_stdout)

    def test_more_devices_than_the_cap_are_never_matched_by_position(self):
        # Review of #3935 (P2, invariant 12): past NVSNAP_IBV_MAX_DEVS the
        # order was truncated. Built with a cap of 1, two devices refuse.
        probe = os.path.join(self.tmp, "probe_cap1")
        if not os.path.exists(probe):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-I", IBV_INC, "-I",
                            CUDA_INC, self.pci_define(), "-DNVSNAP_IBV_MAX_DEVS=1", "-I", SRC, "-rdynamic", "-o", probe,
                            os.path.join(self.tmp, "probe.c"), "-ldl", "-lpthread"], check=True)
        p = subprocess.run([probe, "unsorted"], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake,
                                    FAKE_NIC_ROOT=self.nic_root()))
        self.assertIn("reply: err RDMA device fake0 is not here, and this process has more than 1 RDMA devices: "
                      "cannot match it by position", p.stdout, p.stdout + p.stderr)

    def evid(self, ev, pod="renamed", topo="flat", **env):
        self.topo = topo
        try:
            return subprocess.run([os.path.join(self.tmp, "app"), os.path.join(self.tmp, "libnvsnap_ibv.so"), pod],
                                  capture_output=True, text=True, timeout=60,
                                  env=dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake,
                                           FAKE_NIC_ROOT=self.nic_root(), **({"APP_EVID": ev} if ev else {}), **env))
        finally:
            self.topo = "flat"

    def test_same_pcie_topology_matches_by_position(self):
        # Two switches: fake0 and nicB share the GPU's, fake1 and nicA the
        # other. Each position sits as before.
        p = self.evid(None, topo="split")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s); fake0 on nicB, fake1 on nicA\n", p.stdout)

    def test_nics_swapped_across_switches_are_refused(self):
        # Review of #3935 (design gap): a position alone is not the NIC.
        # nicB, at fake0's position, is on the other switch than the GPU.
        p = self.evid(None, topo="swapped")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and nicB does not sit relative to the GPUs as fake0 "
                      "did (PCIe topology): cannot match it by position", p.stdout)

    def test_nics_swapped_where_only_the_second_gpu_tells_are_refused(self):
        # Review of #3935 (P2-b): GPU 0 sits as far from every NIC, so only
        # GPU 1's column tells nicB (at fake0's position) is on the other
        # switch. Every GPU's column is compared, not the first only.
        p = self.evid(None, topo="zswapped", APP_GPUS="0000:1B:00.0,0000:2B:00.0")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and nicB does not sit relative to the GPUs as fake0 "
                      "did (PCIe topology): cannot match it by position", p.stdout)

    def test_two_gpus_and_the_same_topology_match_by_position(self):
        # The control: the same two GPUs, each NIC where its predecessor was.
        p = self.evid(None, topo="zsame", APP_GPUS="0000:1B:00.0,0000:2B:00.0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s); fake0 on nicB, fake1 on nicA\n", p.stdout)

    def test_restore_reads_the_gpus_bus_ids_the_tool_sent_not_the_drivers(self):
        # Review of #3935 (P2-a): the process now runs on GPU 2b (switch Y),
        # while the driver inside it still reports the captured GPU (1b, X).
        # By the bus ID the tool sent, nicB (X) does not sit as fake0 did.
        p = self.evid(None, topo="split", APP_GPUBUS="0000:2B:00.0")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and nicB does not sit relative to the GPUs as fake0 "
                      "did (PCIe topology): cannot match it by position", p.stdout)
        # And where the NICs moved with the GPU, they match, although the
        # driver's (stale) bus ID says otherwise.
        p = self.evid(None, topo="swapped", APP_GPUBUS="0000:2B:00.0")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s); fake0 on nicB, fake1 on nicA\n", p.stdout)

    def test_restore_without_the_gpus_bus_ids_is_refused(self):
        # Review of #3935 (P2-a): a tool that sent none (an older one): the
        # driver's bus IDs are the captured GPUs', no proof of the topology.
        p = self.evid(None, APP_GPUBUS="none")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and this restore was not told the PCI bus IDs of "
                      "this process's GPUs now", p.stdout)
        # By name it needs none.
        p = self.evid(None, pod="", APP_GPUBUS="none")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)

    def test_unknown_port_count_at_the_release_is_refused(self):
        # Review of #3935 (P3, M21): the release could not read the port
        # count: a device in its place cannot be shown to have the same.
        p = self.evid(None, APP_QDEV="1")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device nicB in place of fake0: not the same port count (-1 at the release): "
                      "cannot match it by position", p.stdout)

    def test_a_port_only_moved_to_init_is_checked_too(self):
        # Pass 15: the queue pairs are captured at INIT and nothing queried
        # their port: its link layer is recorded at INIT, and the port is
        # checked as any used one.
        p = self.evid("down", APP_INIT="only")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device nicB port 1 in place of fake0: not ACTIVE: cannot match it by position",
                      p.stdout)
        p = self.evid("ll", APP_INIT="only")
        self.assertIn("restore: err RDMA device nicB port 1 in place of fake0: another link layer: cannot match it by "
                      "position", p.stdout)

    def test_a_port_unreadable_at_init_refuses_the_capture(self):
        p = self.evid(None, APP_INIT="fail")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertRegex(p.stdout, r"suspend: err queue pair \d+: its port or port address could not be read when it "
                                   r"was set up")

    def test_another_gpu_count_is_refused(self):
        p = self.evid("gpus")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and this process has 2 GPU(s) where it had 1: cannot "
                      "match it by position", p.stdout)

    def test_unreadable_gpu_path_is_refused(self):
        p = self.evid("gpumissing")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and the PCIe topology of this process's GPUs and RDMA "
                      "devices could not be read: cannot match it by position", p.stdout)

    def test_another_link_layer_is_refused(self):
        p = self.evid("ll")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device nicB port 1 in place of fake0: another link layer: cannot match it by "
                      "position", p.stdout)

    def test_a_port_not_active_is_refused(self):
        p = self.evid("down")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device nicB port 1 in place of fake0: not ACTIVE: cannot match it by position",
                      p.stdout)

    def test_another_port_count_is_refused(self):
        p = self.evid("ports")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device nicB in place of fake0: not the same port count (1 at the release): "
                      "cannot match it by position", p.stdout)

    def test_port_query_failure_fails_the_restore(self):
        # Review of #3935: a port that cannot be queried kept its old LID,
        # which "map" published as its new one. By name too.
        p = self.evid("qfail", pod="")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err fake0 port 1: query_port:", p.stdout)

    def test_retry_after_a_rail_failed_refuses_the_gid_the_other_lost(self):
        # Pass 16 (#3935): the same refusal as a fresh restore gives
        # (test_retry_checks_the_gids_again's first attempt).
        fresh = "err fake0 port 1: no GID of the address family and type (RoCE v2) index 3 had"
        p = self.app("gidgone")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device fake1 is not here\n", p.stdout)
        self.assertIn("restore: " + fresh + "\n", p.stdout)
        p = self.app("gidgonepos")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device nicC is not here\n", p.stdout)
        self.assertIn("restore: err fake1 port 1: no GID of the address family and type (RoCE v2) index 3 had\n",
                      p.stdout)
        self.assertNotIn("restored: ok", p.stdout)

    def test_retry_checks_the_gids_again(self):
        # Review of #3935 (P3): a device whose GID check failed is closed
        # again, so the retry checks it again instead of taking it as done.
        p = self.app("gidretry")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err fake0 port 1: no GID of the address family and type (RoCE v2) index 3 had",
                      p.stdout)
        self.assertIn("restore: err fake0 port 1: no GID of the address family and type (RoCE v2) index 3 had", p.stdout)

    def test_next_release_forgets_the_match_by_position(self):
        # Review of #3935 (P3): the second checkpoint's NICs swap PCI
        # addresses. Every name is here: by name, with no substitution.
        p = self.app("renamedswap")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s); fake0 on nicB, fake1 on nicA\n", p.stdout)
        self.assertIn("round=1 restored: ok re-created 4 queue pair(s)\n", p.stdout)

    def test_restore_with_no_nics_names_the_counts(self):
        # Review: with no NIC left the reply named an ordering mismatch.
        p = self.app("none")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("this process has 0 RDMA device(s) where it had 2", p.stdout)

    def test_retry_after_an_attempt_that_opened_nothing_matches_by_name(self):
        # Review: an attempt that failed before opening any device still
        # kept the match by position; with the release's order unknown,
        # every retry then failed though every captured name was back.
        self.no_pci = "fake0"
        try:
            p = self.app("early")
        finally:
            self.no_pci = None
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device fake0 is not here, and the PCI order", p.stdout)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s)\n", p.stdout)

    def test_retry_after_an_empty_enumeration_matches_by_name(self):
        # Pass 14: an empty first enumeration latched the match by
        # position, and the retry swapped the two named rails.
        p = self.app("emptyfirst")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("round=0 first: -1 err RDMA device fake0 is not here, and this process has 0 RDMA device(s) "
                      "where it had 2", p.stdout)
        self.assertIn("round=0 restored: ok re-created 4 queue pair(s)\n", p.stdout)  # no substitution

    def probe(self, case, how=None, **env):
        e = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake)
        e.update(env)
        p = subprocess.run([os.path.join(self.tmp, "probe"), case] + ([how] if how else []), capture_output=True,
                           text=True, timeout=60, env=e)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.probe_stdout = p.stdout  # with the "connect: <reply>" lines
        self.probe_stderr = p.stderr
        return dict(kv.split("=", 1) for line in p.stdout.splitlines() for kv in line.split() if "=" in kv)

    # The connect replies the probe prints ("connect: <reply>"), exactly.
    GID = r"[0-9a-f]{32}"
    REFUSAL = {
        "dangling": r"err the verbs exchange has a malformed row: ibvq:[0-9a-f]{32}:99999",
        "wsdangling": r"err the verbs exchange has a malformed row: ibvq:0{32}:99999",
        "portshort": r"err the verbs exchange has a malformed row: ibvp:%s:\d+ 0" % GID,
        "qjunk": r"err the verbs exchange has a malformed row: ibvq:%s:\d+:\d+ \d+junk" % GID,
        "maxtoken": r"err the verbs exchange has a malformed row: ibvq:%s:99999:4294967295 12345" % GID,
        "nosep": r"err the verbs exchange has a malformed row: ibvq:%s:\d+:0+" % GID,
        "wrapcount": r"err the verbs exchange has \d+ of the 4294967\d{3} key rows for the peer of queue pair \d+",
        "dir": r"err cannot read the verbs exchange /tmp/ibvmap\w{6}: Is a directory",
        "omit": r"err the verbs exchange has no queue pair row for the peer of queue pair \d+ \(peer qpn \d+\)",
        "noport": r"err the verbs exchange has no port row for the peer of queue pair \d+ \(peer qpn \d+\)",
        "unreadable": r"err cannot read the verbs exchange /tmp/ibvmap\w{6} \(No such file or directory\): "
                      r"no new number for the peer of queue pair \d+",
        "dupq": r"err the verbs exchange has two different rows for ibvq:%s:\d+:\d+ \(\d+ and \d+\)" % GID,
        "silent": r"err the verbs exchange has queue pair rows from a sender \(7\) with no key count row, for the peer "
                  r"of queue pair \d+",
        "dupp": r"err the verbs exchange has two different rows for ibvp:%s:\d+" % GID,
        "dupk": r"err the verbs exchange has two different rows for ibvk:%s:\d+ \(\d+ and \d+\)" % GID,
        "nokey": r"err the verbs exchange has 0 of the 1 key rows for the peer of queue pair \d+",
        "nokeys": r"err the verbs exchange has 0 of the 1 key rows for the peer of queue pair \d+",
        "nocount": r"err the verbs exchange has no key count row for the peer of queue pair \d+",
        "portless": r"err the verbs exchange has no port row for port 5{32}",
    }

    def assertRefused(self, how, out):
        self.assertRegex(self.probe_stdout, r"(?m)^connect: %s$" % self.REFUSAL[how])

    def test_lookup_sees_one_table_while_it_grows(self):
        out = self.probe("maprace")
        self.assertEqual(out["reads_ok"], "1", out)
        self.assertEqual(out["misses"], "0", "a lookup missed a key while the table grew")

    def test_call_in_the_provider_finishes_during_suspend(self):
        out = self.probe("portdrain")
        self.assertEqual((out["fence_waiting"], out["inflight_seen"]), ("1", "1"), out)
        self.assertEqual(out["returned_before_query"], "0", "the fence returned with a query still in the provider: %s" % out)
        self.assertEqual(out["fence"], "0", "a port query that finished during the suspend made it fail: %s" % out)

    def test_creation_counts_until_registered(self):
        out = self.probe("pdgate")
        self.assertEqual(out["inflight_while_registering"], "1", "a created object left the gate before its shadow")
        self.assertEqual((out["suspend"], out["live_pds"]), ("0", "0"), out)

    def test_two_pollers_take_distinct_saved_completions(self):
        out = self.probe("twopollers")
        self.assertEqual((out["ordered"], out["more"]), ("1", "0"), out)

    def test_a_failed_marker_preserves_the_whole_poll(self):
        for at in range(3):
            with self.subTest(at=at):
                out = self.probe("badmarker%d" % at)
                self.assertEqual((out["rc"], out["held"], out["markers"]), ("-1", "0", "0"), out)
                self.assertEqual((out["records"], out["posted"]), ("0", "0"), out)
                self.assertEqual((out["match"], out["more"]), ("1", "0"), out)

    def test_a_receive_flushed_during_the_drain_cannot_be_replayed(self):
        for when in ("fence", "direct", "release"):
            with self.subTest(when=when):
                out = self.probe("flush" + when)
                self.assertEqual((out["rc"], out["posted"]), ("-1", "0"), out)
                if when == "release":  # peers may already have released
                    self.assertEqual((out["doomed"], out["held"]), ("1", "1"), out)
                else:
                    self.assertEqual((out["doomed"], out["held"]), ("0", "0"), out)
                    self.assertEqual((out["match"], out["more"]), ("1", "0"), out)

    def test_fence_writes_never_reach_nccl(self):
        out = self.probe("markers")
        self.assertNotEqual(out["fence"], "0", out)
        self.assertEqual(out["fence_again"], "0", out)
        self.assertEqual(out["markers_to_nccl"], "0", "a fence write's completion went to NCCL")

    def test_queue_pairs_nccl_connects_after_a_restore_reach_their_peer(self):
        out = self.probe("lateconnect")
        self.assertEqual((out["create"], out["modify"]), ("1", "0"), self.probe_stdout)
        self.assertEqual((out["polled"], out["status"], out["landed"]), ("1", "0", "1"),
                         "a connection NCCL made after the restore used the addresses or keys from before it")

    def test_new_queue_pair_never_takes_a_number_peers_translate(self):
        out = self.probe("latecollide")
        self.assertEqual(out["create"], "1", self.probe_stdout)
        self.assertEqual(out["distinct"], "1", "a queue pair created after the restore has a number a peer maps to another")
        self.assertEqual((out["status"], out["landed"]), ("0", "1"), self.probe_stdout)

    def test_new_objects_avoid_numbers_another_process_on_the_port_had(self):
        out = self.probe("othercollide")
        self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"),
                         "a queue pair or registration got a number another process on the port had before the restore")

    def test_first_objects_after_an_in_place_restore_avoid_another_process_numbers(self):
        out = self.probe("firstgid")
        self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"),
                         "a process that read its GID after the exchange got numbers peers translate to another process")

    def test_new_objects_avoid_numbers_reserved_on_a_port_never_queried(self):
        # The P1: a dual-port NIC; numbers peers translate under port 2's
        # GID, and this process queried no port, or only port 1.
        for how in (None, "port1"):
            with self.subTest(how=how):
                out = self.probe("dualport", how)
                self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"),
                                 "a new object got a number reserved under a port this process never queried (%s)" % how)

    def test_new_objects_avoid_numbers_reserved_under_every_new_gid_an_old_one_had(self):
        # An old GID mapped to this NIC by one exchange and elsewhere by a
        # later one kept beside it: both aliases still reserve its numbers.
        out = self.probe("aliases")
        self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"),
                         "a retained reservation lost the alias that put it on this NIC")

    def test_new_objects_treat_reservations_as_theirs_when_the_gid_table_cannot_be_read(self):
        out = self.probe("scanfail")
        self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"),
                         "a GID table read that failed let a new object take a reserved number")

    def test_reservations_on_another_nic_leave_this_nics_numbers_alone(self):
        # Control for the reservation scan: numbers reserved only under the
        # other NIC's GID. Without the scan every reservation would look
        # local, and this NIC would reject its first numbers.
        out = self.probe("otherdev")
        self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "0", "1", "0"),
                         "a reservation on another NIC made this one reject its numbers: " + self.probe_stdout)

    def test_lid_addressed_peer_is_found_under_the_row_holding_its_queue_pair(self):
        out = self.probe("lidrow")
        self.assertEqual((out["setup"], out["cycle"]), ("0", "0"), self.probe_stdout)
        self.assertEqual((out["polled"], out["status"], out["landed"]), ("1", "0", "1"), self.probe_stdout)

    def test_exchange_entry_without_its_port_row_fails_the_connect(self):
        out = self.probe("stalemap", how="portless")
        self.assertNotEqual(out["connect"], "0", "an exchange entry with no port row was published: %s" % out)
        self.assertEqual(out["untouched"], "1", out)
        self.assertRefused("portless", out)

    def test_rollback_after_a_restore_keeps_avoiding_numbers_peers_translate(self):
        out = self.probe("othercollide", "rollback")
        self.assertEqual(out["rollback"], "0", self.probe_stdout)
        self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"),
                         "after a remap that could not read its exchange, a new object got a number peers translate")

    def test_fence_is_not_held_by_a_stalled_gid_lookup_at_connect(self):
        # Review: the connect's lookup of a stale GID entry asked the
        # provider while holding the object lock; a fence then waited on
        # that lock before its 2 s drain timer started, without end.
        out = self.probe("lazyblock")
        self.assertEqual(out["gid_in"], "1", "the connect never reached the provider's GID query: " + self.probe_stdout)
        self.assertEqual(out["fence_done"], "1", "the fence waited on a stalled GID lookup: " + self.probe_stdout)
        # Review: a lookup outside the verbs gate too would let the fence
        # succeed with the provider still blocked.
        self.assertEqual((out["fence_rc"], out["drain_timeout"]), ("-1", "1"), self.probe_stdout)

    def test_rejected_number_that_cannot_be_destroyed_refuses_the_checkpoint(self):
        # Review: the provider refused to destroy a queue pair (and a
        # registration) rejected for a number peers translate; its only
        # handle was dropped and the capture went on.
        # One process per kind (review): either one alone must refuse.
        for how in ("strandqp", "strandmr"):
            with self.subTest(how=how):
                out = self.probe("othercollide", how)
                self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"),
                                 self.probe_stdout)
                self.assertNotEqual(out["fence"], "0", "a capture went on past a rejected object it could not destroy")

    def test_numbers_are_unique_per_device_across_contexts(self):
        # Review: the live-number checks compared contexts, so a second
        # context on the same NIC could get the visible number of a queue
        # pair (registration) of the first, which peers already use.
        out = self.probe("samedev")
        self.assertEqual(out["moved"], "1", "the restore kept the provider's numbers: " + self.probe_stdout)
        self.assertEqual((out["qp"], out["qpn_free"], out["mr"], out["rkey_free"]), ("1", "1", "1", "1"), self.probe_stdout)

    def test_number_reserved_between_check_and_record_is_not_kept(self):
        # Review: the check of a new queue pair's (registration's) number
        # and its record were two omu sections; a remap's reservation of
        # that number in between went unseen, and the object kept a number
        # peers translate. The reservation is made inside the provider's
        # destroy of the rejected candidate, in that window.
        out = self.probe("othercollide", "race")
        self.assertEqual((out["qp"], out["mr"], out["raced"]), ("1", "1", "1"), self.probe_stdout)
        self.assertEqual((out["qp_reserved"], out["mr_reserved"]), ("0", "0"),
                         "an object kept a number reserved before it was recorded: " + self.probe_stdout)

    def test_provider_error_on_a_retry_is_kept(self):
        # Review: one colliding candidate, then the provider fails out of
        # memory: NCCL must see ENOMEM, not EAGAIN (every try collided).
        out = self.probe("othercollide", "enomem")
        self.assertEqual((out["qp"], out["mr"]), ("0", "0"), self.probe_stdout)
        self.assertEqual((out["qp_errno"], out["mr_errno"]), ("ENOMEM", "ENOMEM"), self.probe_stdout)

    def test_queue_pairs_at_init_on_both_ends_at_the_capture_reach_each_other(self):
        out = self.probe("initpair")
        self.assertEqual(out["modify"], "0", self.probe_stdout)
        self.assertEqual((out["polled"], out["status"], out["landed"]), ("1", "0", "1"),
                         "NCCL connected two queue pairs restored at INIT with their numbers from before, untranslated")

    def test_queue_pairs_at_init_with_no_connected_queue_pair_reach_each_other(self):
        # initpair with no connected pair beside it: the INIT queue pairs'
        # own port and key rows must be in the exchange.
        out = self.probe("initonly")
        self.assertEqual(out["modify"], "0", self.probe_stdout)
        self.assertEqual((out["polled"], out["status"], out["landed"]), ("1", "0", "1"),
                         "with only INIT queue pairs at the capture, the exchange left out their port or key rows")

    def test_unopenable_exchange_while_held_keeps_the_peer_table(self):
        # Nothing wants a peer (only INIT queue pairs), NCCL's calls held:
        # a remap that cannot open its exchange fails and keeps the table
        # the last good one published, so NCCL's later connect translates.
        out = self.probe("initlost")
        self.assertNotEqual(out["lost_connect"], "0", "a remap with no exchange published an empty peer table as success")
        self.assertEqual(out["modify"], "0", self.probe_stdout)
        self.assertEqual((out["polled"], out["status"], out["landed"]), ("1", "0", "1"),
                         "the peer table was dropped by a remap that could not open its exchange")

    def test_two_contexts_on_one_nic_count_every_key(self):
        for env in ({}, {"PROBE_QPORT": "1"}):
            out = self.probe("twoctx", **env)
            self.assertEqual((out["setup"], out["cycle"]), ("0", "0"),
                             "a restore with the NIC opened twice was refused (%s): %s" % (env, self.probe_stdout))
            # One key count row, counting both contexts' registrations, and
            # both key rows, old -> new.
            self.assertEqual((out["counts"], out["count"], out["keys"]), ("1", "2", "2"), self.probe_stdout)
            self.assertEqual((out["key1"], out["key2"]), ("1", "1"),
                             "a context's registration is missing from the exchange (%s): %s" % (env, self.probe_stdout))

    def test_swapped_gid_indexes_translate_once(self):
        out = self.probe("gidswap")
        self.assertEqual((out["restored_a"], out["restored_e"]), ("4", "3"), out)
        self.assertEqual((out["new_from_3"], out["new_from_4"]), ("4", "3"),
                         "a connection made after the restore got a GID index of another RoCE type: %s" % out)

    def test_gid_entry_no_queue_pair_used_is_looked_up_at_the_connection(self):
        out = self.probe("gidunused", "moved")
        self.assertEqual((out["modify"], out["sgid"]), ("0", "3"),
                         "a connection after the restore used an entry's index from before it: %s" % out)

    def test_connection_with_no_gid_of_its_type_left_is_refused(self):
        out = self.probe("gidunused", "gone")
        self.assertNotEqual(out["modify"], "0", out)
        self.assertNotEqual(out["state"], str(2), out)  # IBV_QPS_RTR: never reached

    def test_remap_publishing_only_a_peer_table_checks_its_key_rows(self):
        self.assertEqual(self.probe("peeronly", "ok")["connect"], "0", self.probe_stdout)
        out = self.probe("peeronly", "nocount")
        self.assertNotEqual(out["connect"], "0", "a peer table without its key count row was published")
        self.assertRegex(self.probe_stdout, r"(?m)^connect: err the verbs exchange has no key count row for port 5{32}$")
        out = self.probe("peeronly", "short")
        self.assertNotEqual(out["connect"], "0", "a peer table missing a key row was published")
        self.assertRegex(self.probe_stdout, r"(?m)^connect: err the verbs exchange has 1 of the 2 key rows for port 5{32}$")

    def test_new_registration_never_takes_an_rkey_peers_translate(self):
        out = self.probe("rkeycollide")
        self.assertEqual((out["reg"], out["distinct"], out["real_ok"]), ("1", "1", "1"),
                         "a registration after the restore has an rkey a peer maps to another buffer")

    def test_address_of_a_queue_pair_connecting_during_the_fence_is_recorded(self):
        out = self.probe("rtrfence")
        self.assertEqual((out["modify_in"], out["drain_wait"]), ("1", "1"),
                         "the fence did not start while the move to RTR was in the provider: %s" % self.probe_stdout)
        self.assertEqual(out["fence"], "0", self.probe_stdout)
        self.assertEqual(out["recorded"], "1", "the fence accepted a queue pair at RTR whose GID was not recorded")

    def test_address_that_cannot_be_read_refuses_the_checkpoint(self):
        out = self.probe("rtrgidfail")
        self.assertEqual(out["modify"], "0", self.probe_stdout)
        self.assertNotEqual(out["fence"], "0", "a queue pair whose GID could not be read was checkpointed")
        self.assertIn("address", self.probe_stdout)

    def test_refused_destroy_keeps_the_object_tracked(self):
        out = self.probe("refusedestroy")
        self.assertEqual(out["refused"], "1111", out)
        self.assertEqual((out["tracked"], out["qp_slot"], out["qp_receives"]), ("1111", "1", "1"),
                         "a destroy the provider refused dropped the object's tracking (cq, pd, qp, mr)")
        self.assertEqual((out["again"], out["left"]), ("0", "0000"), self.probe_stdout)

    def test_rejected_receive_keeps_an_older_one_with_the_same_wr_id(self):
        out = self.probe("dupwrid")
        self.assertEqual(out["rejected"], "1", out)
        self.assertEqual((out["added"], out["kept_a"], out["kept_b"]), ("1", "1", "0"),
                         "a rejected receive removed the outstanding one with its wr_id")

    def test_receive_completed_during_a_rejected_post_is_retired(self):
        # Two threads post a receive with the same wr_id; the second
        # completes while the first is still in the provider, which then
        # rejects it. Only the rejected receive's record may go, and the
        # completion must retire the completed one's: a record left behind
        # is a receive a restore posts again over a reused buffer.
        out = self.probe("dupwridrace")
        self.assertEqual(out["b_waits"], "1", "B did not wait on the receive lock while A was in the provider: %s" % out)
        self.assertEqual((out["a_in"], out["a_rejected"], out["b_posted"], out["completed"]), ("1", "1", "1", "1"), out)
        self.assertEqual((out["records"], out["left_b"], out["provider"]), ("0", "0", "0"),
                         "a completed receive stayed recorded for a restore to post again: %s" % out)

    def test_long_chains_post_from_a_small_stack(self):
        # 4,096 receives and 4,096 sends, each in one post, from a thread
        # with a 16 KiB stack: no copy or record sized by the chain may be on
        # the caller's stack. The fake holds 64 receives and refuses the rest.
        out = self.probe("smallstack")
        for t in ("t0", "t1"):
            self.assertEqual((out[t + "_recv_rc"], out[t + "_recv_bad"]), (str(errno.EINVAL), "64"), out)
            self.assertEqual((out[t + "_recorded"], out[t + "_posted"]), ("64", "64"), out)
            self.assertEqual((out[t + "_send_rc"], out[t + "_send_bad"]), ("0", "0"), out)
            self.assertEqual(out[t + "_sends"], "4096", "the provider did not get the whole send chain: %s" % out)

    def test_post_that_cannot_allocate_is_refused_whole(self):
        out = self.probe("nomem")
        for t in ("t0", "t1"):
            self.assertEqual((out[t + "_recv_rc"], out[t + "_recv_bad_first"]), (str(errno.ENOMEM), "1"), out)
            self.assertEqual((out[t + "_recorded"], out[t + "_posted"]), ("0", "0"), out)
        self.assertEqual((out["t1_send_rc"], out["t1_send_bad_first"]), (str(errno.ENOMEM), "1"), out)
        self.assertEqual(out["t1_sends"], "0", "a refused send chain reached the provider: %s" % out)

    def test_failed_completion_refuses_the_checkpoint(self):
        out = self.probe("failedwc")
        self.assertEqual((out["polled"], out["status_failed"]), ("1", "1"), out)
        self.assertEqual(out["receives_kept"], "1", "a failed send's completion retired a receive")
        self.assertNotEqual(out["fence"], "0", "a queue pair with a failed completion was checkpointed")

    def test_suspend_lets_event_acknowledgements_finish(self):
        out = self.probe("events")
        self.assertEqual(out["event_shadow"], "1", out)
        self.assertEqual((out["suspend"], out["qps_destroyed"]), ("0", "1"), out)

    def test_suspend_refuses_unacknowledged_events(self):
        out = self.probe("events_noack")
        self.assertNotEqual(out["suspend"], "0", out)
        self.assertEqual((out["qps_destroyed"], out["reason"]), ("0", "unacked"), out)
        self.assertLess(int(out["took_ms"]), 2900, out)

    def test_load_after_a_refused_first_release_succeeds(self):
        # Review: a release refused before it destroys anything (here an
        # unacknowledged event) leaves contexts that were never released,
        # with no recorded device name. The rollback's "load" took that for
        # a moved device, chose positional mapping and refused the open
        # context; remap then never ran and the workload stayed released.
        out = self.probe("refused_load")
        self.assertNotEqual(out["suspend"], "0", out)
        self.assertEqual(out["qps_destroyed"], "0", out)
        self.assertEqual((out["restore"], out["same_ctx"]), ("0", "1"), out)

    def test_async_wait_that_outlived_a_restore_polls_again(self):
        out = self.probe("asyncgen", ASYNCGEN="1")
        self.assertEqual(out["provider_reads"], "0", "read the replaced context's events without polling it")
        self.assertEqual(out["repolled"], "1", out)

    def test_new_registration_after_restore_gets_its_own_key(self):
        out = self.probe("newkey")
        self.assertEqual(out["real_collides"], "1", out)
        self.assertEqual((out["old_ok"], out["new_ok"], out["distinct"]), ("1", "1", "1"), out)

    def test_retried_restore_sets_up_a_failed_queue_pair_again(self):
        out = self.probe("retry")
        self.assertNotEqual(out["first"], "0", out)
        self.assertEqual((out["retry"], out["state_init"], out["receives"]), ("0", "1", "1"), out)

    def test_retried_connect_goes_on_from_rtr(self):
        out = self.probe("remapretry")
        self.assertNotEqual(out["first"], "0", out)
        self.assertEqual((out["retry"], out["state_rts"]), ("0", "1"), out)

    def test_second_restore_never_uses_the_first_restores_numbers(self):
        # The second restore's exchange lacks qa's peer: its queue pair
        # row, its port row, or the whole file. The connect must fail
        # before any queue pair leaves INIT.
        for how in ("omit", "noport", "unreadable", "dangling", "dir", "wsdangling", "portshort", "qjunk", "maxtoken",
                    "nosep"):
            with self.subTest(how=how):
                out = self.probe("stalemap", how=how)
                self.assertNotEqual(out["connect"], "0",
                                    "connected with the previous restore's mapping (%s): %s" % (how, out))
                self.assertEqual(out["untouched"], "1", out)
                self.assertRefused(how, out)

    def test_missing_key_rows_fail_the_connect(self):
        # A peer's key rows, or their count, missing from the exchange: a
        # key NCCL sends would otherwise go out untranslated.
        for how in ("nokey", "nokeys", "nocount", "silent", "wrapcount"):
            with self.subTest(how=how):
                out = self.probe("stalemap", how=how)
                self.assertNotEqual(out["connect"], "0", "connected without the peer's keys (%s): %s" % (how, out))
                self.assertEqual(out["untouched"], "1", out)
                self.assertRefused(how, out)

    def test_refused_retries_free_the_tables_they_outgrow(self):
        # 40 count rows outgrow the first count table, then a malformed row
        # refuses the exchange: 200 such retries must not grow the heap
        # (each kept a superseded table before).
        out = self.probe("leakretry")
        self.assertEqual(out["refused"], "201", self.probe_stdout)
        self.assertLess(int(out["grew"]), 16384, "the heap grew %s bytes over 200 refused retries" % out["grew"])

    def test_conflicting_duplicate_rows_fail_the_connect(self):
        # Two rows for one queue pair (or one port) with different values:
        # the last one must not win.
        for how in ("dupq", "dupp", "dupk"):
            with self.subTest(how=how):
                out = self.probe("stalemap", how=how)
                self.assertNotEqual(out["connect"], "0", "a conflicting duplicate row was used (%s): %s" % (how, out))
                self.assertEqual(out["untouched"], "1", out)
                self.assertRefused(how, out)

    def test_second_restore_with_a_complete_exchange_connects(self):
        # As it is, and with every row twice (two processes on one port
        # both send its rows): identical duplicates are fine.
        for how in ("complete", "twice", "foreign"):
            with self.subTest(how=how):
                out = self.probe("stalemap", how=how)
                self.assertEqual((out["connect"], out["untouched"], out["completed"]), ("0", "0", "1"), out)

    def test_remap_without_a_restore_keeps_the_mapping(self):
        out = self.probe("remapnorelease")
        self.assertEqual((out["connect"], out["completed"]), ("0", "1"), out)

    def test_retried_connect_with_another_mapping_fails(self):
        # Also when something asked NCCL's calls to run between the tries.
        for how in (None, "open"):
            with self.subTest(how=how):
                out = self.probe("remapchanged", how=how)
                self.assertNotEqual(out["first"], "0", out)
                self.assertNotEqual(out["retry"], "0", "a queue pair at RTR with the old peer number was finished: %s" % out)
                self.assertEqual((out["still_rtr"], out["held"]), ("1", "1"), out)

    def test_failed_fence_keeps_nccl_held_while_a_queue_pair_needs_connecting(self):
        out = self.probe("reopenpending")
        self.assertNotEqual(out["first"], "0", out)
        self.assertNotEqual(out["fence"], "0", out)
        self.assertEqual((out["held_after_fence"], out["rtr_a"]), ("1", "1"), "NCCL let go with qb unconnected: %s" % out)
        self.assertEqual((out["retry"], out["held_after_open"]), ("0", "0"), out)

    def test_refused_retry_keeps_the_last_valid_tables(self):
        out = self.probe("refusedretry")
        self.assertNotEqual(out["retry"], "0", out)
        self.assertEqual(out["completed"], "1", "a refused remap left the peer tables cleared: %s" % out)

    def test_remap_after_nccl_was_let_go_without_an_open_is_a_noop(self):
        out = self.probe("stalertr")
        self.assertEqual((out["connect"], out["held"]), ("0", "0"), out)
        self.assertNotEqual(out["fence"], "0", out)
        self.assertEqual((out["rtr_a"], out["noop"]), ("0", "0"), "a stale record made a no-op remap refuse: %s" % out)

    def test_remap_refuses_a_queue_pair_captured_mid_connect(self):
        out = self.probe("midconnect")
        self.assertNotEqual(out["refused"], "0", out)
        self.assertRegex(self.probe_stdout, r"(?m)^connect: err the verbs exchange has no queue pair row for the peer "
                                            r"of queue pair \d+ \(peer qpn \d+\)$")
        # With a row for the INIT side the remap succeeds, and the connection
        # NCCL then makes itself, with the numbers from before, is translated.
        self.assertEqual(out["alt_connect"], "0", self.probe_stdout)
        self.assertEqual((out["nccl_connect"], out["alt_completed"]), ("0", "1"), out)

    def test_retry_checks_queue_pairs_already_at_rts(self):
        out = self.probe("partialkeys")
        self.assertNotEqual(out["first"], "0", out)
        self.assertNotEqual(out["partial"], "0", "a retry without the first device's rows finished: %s" % out)
        self.assertEqual(out["held_after_partial"], "1", out)
        self.assertEqual(out["full"], "0", self.probe_stdout)
        self.assertEqual(out["completed"], "1", out)

    def test_retry_with_another_peer_for_a_queue_pair_at_rts_fails(self):
        # The peer's queue pair number, LID or GID changes; the reply names
        # the field and both values.
        field = {"bump": r"qpn \d+", "lidbump": r"LID \d+", "gidbump": r"GID [0-9a-f]{32}"}
        for how in ("bump", "lidbump", "gidbump"):
            with self.subTest(how=how):
                out = self.probe("rtschanged", how=how)
                self.assertEqual((out["qa_rts"]), "1", out)
                self.assertNotEqual(out["first"], "0", out)
                self.assertNotEqual(out["retry"], "0", "qa at RTS kept its old peer while the retry gave another: %s" % out)
                # The values the exchange had and gives instead, not only
                # their shape: the installed one first.
                self.assertNotEqual(out["was"], out["now"], out)
                self.assertRegex(out["now"], {"bump": r"^\d+$", "lidbump": r"^\d+$", "gidbump": r"^[0-9a-f]{32}$"}[how], out)
                self.assertRegex(self.probe_stdout, r"(?m)^connect: err queue pair \d+ was connected to peer %s %s in this "
                                                    r"restore, and this exchange gives %s$"
                                 % (field[how].split(" ", 1)[0], re.escape(out["was"]), re.escape(out["now"])))

    def test_queue_pair_nccl_connects_after_the_restore_is_not_pending(self):
        out = self.probe("lateqp")
        self.assertEqual(out["nccl_connect"], "0", out)
        self.assertEqual(out["held_after_open"], "0", "NCCL's calls stayed held for a queue pair NCCL connected: %s" % out)
        self.assertEqual(out["remap"], "0", out)

    def test_exchange_sends_connected_queue_pairs_and_ports_an_init_queue_pair_may_use(self):
        out = self.probe("mapnoav")
        self.assertEqual(out["rows_qc"], "0", "a queue pair row for a queue pair without an RTR address: %s" % out)
        # The entry's GID differs before and after the move, so a row with
        # the old one cannot pass as fresh.
        self.assertEqual(out["moved0"], "1", out)
        self.assertEqual((out["port0"], out["fresh0"]), ("1", "1"),
                         "the GID an INIT queue pair may connect from went without a port row, or with its GID from before: %s"
                         % out)
        self.assertEqual((out["rows_qa"], out["ports"], out["connect"]), ("1", "2", "0"), out)
        # Review: and qc's ibvi row under index 0, which the port row alone
        # does not show.
        self.assertEqual(out["ibvi0"], "1", self.probe_stdout)

    def test_one_old_gid_at_two_addresses_refuses_the_exchange(self):
        # Review: two entries with one old GID, found at different
        # addresses after the restore; one port row went out for both.
        # When they agree they still coalesce into one row.
        for how, want in (("agree", ("1", "1")), ("differ", ("-1", "0"))):
            with self.subTest(how=how):
                out = self.probe("ambiggid", how=how)
                self.assertEqual((out["same_old"], out["entry4"]), ("1", "1"), self.probe_stdout)
                self.assertEqual((out["map"], out["ports"]), want, self.probe_stdout)
                if how == "differ":
                    self.assertIn("is at two addresses after the restore", self.probe_stdout + self.probe_stderr)

    def test_forked_process_sends_its_own_key_count_token(self):
        out = self.probe("forktoken")
        self.assertEqual((out["child_token_set"], out["distinct"], out["parent_kept"]), ("1", "1", "1"), out)

    def test_connect_waits_for_a_call_passing_the_gate(self):
        self.assertEqual(self.probe("connectpass")["connect"], "0", self.probe_stdout)

    def test_open_before_connect_keeps_nccl_held(self):
        out = self.probe("openfresh")
        self.assertEqual(out["held_after_open"], "1", "NCCL's calls ran on queue pairs not yet connected: %s" % out)
        self.assertEqual(out["connect"], "0", self.probe_stdout)
        self.assertEqual((out["held_after_connect_open"], out["completed"]), ("0", "1"), out)

    def test_connect_refuses_while_nccl_can_run(self):
        out = self.probe("connectunheld")
        self.assertNotEqual(out["connect_inflight"], "0", out)
        self.assertNotEqual(out["connect_open"], "0", out)
        self.assertEqual(out["untouched"], "1", out)
        held = r"(?m)^connect: err NCCL's verbs calls are not held \(or one is in progress\): cannot reconnect 2 queue pair\(s\)$"
        self.assertEqual(len(re.findall(held, self.probe_stdout)), 2, self.probe_stdout)

    def test_sends_after_the_fence_wait_for_the_restore(self):
        out = self.probe("fenceheld")
        self.assertEqual(out["sent_before_release"], "0", "a send went out after the fence, before release")
        self.assertEqual((out["sent_after_restore"], out["completed"]), ("1", "1"), out)
        self.assertEqual(out["sent_after_open"], "1", out)
        self.assertEqual(out["held_after_release"], "1", "calls ran again with the real objects destroyed")

    def test_receive_with_too_many_entries_refuses_the_checkpoint(self):
        self.assertNotEqual(self.probe("sge5")["fence"], "0")

    def test_wide_receive_refused_for_memory_does_not_refuse_the_checkpoint(self):
        # Hostile app: a five-entry receive the library refuses (ENOMEM,
        # nothing recorded or posted), then a valid one. Before, the
        # refused one marked the process uncheckpointable for good.
        out = self.probe("sge5nomem")
        self.assertEqual((out["refused"], out["posted"], out["fence"]), ("1", "1", "0"), out)

    def test_wide_receive_rejected_by_a_full_queue_does_not_refuse_the_checkpoint(self):
        # The provider's receive queue is full and it rejects a five-entry
        # receive: nothing of it is outstanding. Before, it marked the
        # process uncheckpointable for good; the accepted ones must fence.
        out = self.probe("sge5full")
        self.assertEqual((out["accepted"], out["rejected"], out["fence"]), ("64", "1", "0"), out)

    def test_release_refused_after_the_fence_keeps_nccl_held(self):
        out = self.probe("refusefenced")
        self.assertEqual(out["fence"], "0", out)
        self.assertNotEqual(out["suspend"], "0", out)
        self.assertEqual((out["held_after_refusal"], out["held_after_open"], out["sent"]), ("1", "1", "0"),
                         "a rank whose peers may be releasing let NCCL post again: %s" % out)
        self.assertEqual(out["doomed"], "1", out)

    def test_doom_while_an_open_is_deciding_still_wins(self):
        out = self.probe("openrace")
        self.assertEqual((out["fence"], out["paused"], out["doom"]), ("0", "1", "1"), out)
        self.assertEqual((out["doomed"], out["held"], out["sent"]), ("1", "1", "0"),
                         "an open decided before the doom let NCCL's calls go after it: %s" % out)

    def test_release_that_could_not_run_after_the_fence_keeps_nccl_held(self):
        out = self.probe("doomiffenced")
        self.assertEqual(out, {"fence": "0", "doom": "1", "doomed": "1", "held_after_open": "1"}, out)
        out = self.probe("doomunfenced")
        self.assertEqual(out, {"fence": "0", "doom": "0", "doomed": "0", "held_after_open": "0"}, out)

    def test_release_timing_out_after_the_fence_never_lets_nccl_go(self):
        out = self.probe("refusetimeout")
        self.assertEqual((out["fence"], out["timeout"]), ("0", "1"), out)
        self.assertNotEqual(out["suspend"], "0", out)
        self.assertEqual((out["opens"], out["held"]), ("0", "1"),
                         "the release's timeout let NCCL's held calls go after the fence: %s" % out)

    def test_release_refused_without_a_fence_lets_nccl_run(self):
        out = self.probe("refuseunfenced")
        self.assertNotEqual(out["suspend"], "0", out)
        self.assertEqual((out["held_after_refusal"], out["held_after_open"], out["sent"]), ("0", "0", "1"), out)
        self.assertEqual(out["doomed"], "0", out)

    def test_tool_rollback_of_a_failed_destroy_reaches_the_new_peer(self):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake, NVSNAP_GPUSHARE_CTL_ON_CUDA_USE="1",
                   LD_PRELOAD=os.path.join(self.tmp, "libnvsnap_gpushare.so"))
        w = subprocess.Popen([os.path.join(self.tmp, "rollback")], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
        self.addCleanup(w.wait)
        self.addCleanup(w.kill)
        sel = selectors.DefaultSelector()
        sel.register(w.stdout, selectors.EVENT_READ)
        line = w.stdout.readline().strip() if sel.select(30) else "<nothing in 30 s>"
        sel.close()
        self.assertEqual(line, "ready", line)
        # The suspend's release fails (one queue pair cannot be destroyed),
        # and the tool rolls the process back.
        s = subprocess.run([self.tool, "--timeout-ms", "10000", "suspend", str(w.pid)], capture_output=True, text=True,
                           timeout=120, env=dict(os.environ, LD_LIBRARY_PATH=self.tmp))
        out = s.stdout + s.stderr
        self.assertNotEqual(s.returncode, 0, out)
        self.assertIn("could not be destroyed", out)
        self.assertIn("suspend failed; rolled back, the workload runs as before", out)
        res, _ = w.communicate("go\n", timeout=60)
        self.assertIn("written=1 data=ok", res,
                      "after the tool's rollback, the queue pair whose destroy failed does not reach its peer:\n" + out + res)

    def test_tool_load_passes_the_gpus_bus_ids_now(self):
        # Review of #3935 (P2-a): the tool, started fresh, sends each GPU's
        # bus ID by UUID ("gpubus"); gpushare passes them, by the device
        # ordinal whose UUID the driver in the process reports, to
        # libnvsnap_ibv before its restore. The process's driver still
        # reports the captured GPU's (1B).
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake, NVSNAP_GPUSHARE_CTL_ON_CUDA_USE="1",
                   LD_PRELOAD=os.path.join(self.tmp, "libnvsnap_gpushare.so"), FAKE_GPUS="0000:1B:00.0")
        w = subprocess.Popen([os.path.join(self.tmp, "rollback")], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(w.wait)
        self.addCleanup(w.kill)
        sel = selectors.DefaultSelector()
        sel.register(w.stdout, selectors.EVENT_READ)
        line = w.stdout.readline().strip() if sel.select(30) else "<nothing in 30 s>"
        sel.close()
        self.assertEqual(line, "ready", line)
        s = subprocess.run([self.tool, "--timeout-ms", "10000", "suspend", str(w.pid)], capture_output=True, text=True,
                           timeout=120, env=dict(os.environ, LD_LIBRARY_PATH=self.tmp, FAKE_GPUS="0000:2B:00.0"))
        out = s.stdout + s.stderr
        self.assertIn("suspend failed; rolled back, the workload runs as before", out)
        # A second cycle whose tool sees other GPUs (other UUIDs): the
        # first cycle's bus ID, under a UUID not sent again, must not
        # stand for the process's GPU.
        w.stdin.write("arm\n")
        w.stdin.flush()
        self.assertEqual(w.stdout.readline().strip(), "armed")
        s = subprocess.run([self.tool, "--timeout-ms", "10000", "suspend", str(w.pid)], capture_output=True, text=True,
                           timeout=120, env=dict(os.environ, LD_LIBRARY_PATH=self.tmp, FAKE_GPUS="0000:3B:00.0",
                                                 FAKE_UUID="7"))
        out += s.stdout + s.stderr
        self.assertIn("suspend failed; rolled back, the workload runs as before", s.stdout + s.stderr)
        res, err = w.communicate("go\n", timeout=60)
        told = [l.split("] ", 1)[1] for l in err.splitlines() if "PCI bus IDs now" in l]
        self.assertEqual(told, ["the GPUs' PCI bus IDs now, by device ordinal (from nvsnap-gpu-suspend): 0000:2B:00.0",
                                "the GPUs' PCI bus IDs now are not known for every device: no RDMA device is matched "
                                "by position"], out + res + err)

    # nvsnap-gpu-suspend reads --gpu-map only when built with CUDA 13
    # headers (CUDA_VERSION >= 13000); without it the tool sends the GPUs
    # now, not the ones they replace.
    @unittest.skipIf(cuda_version() < 13000, "the tool is built without --gpu-map (CUDA headers older than 13)")
    def test_tool_load_passes_each_gpu_its_own_bus_id_when_old_and_new_gpus_overlap(self):
        # Review of #3935 (P2): restored on the same node onto GPUs that
        # overlap the captured ones. Captured on B,C (the process's driver
        # still reports them); now A,B. The map pairs B->A and C->B, so B's
        # UUID is both a GPU now (bus 2b) and a GPU replaced (A's bus, 1b).
        # The process's B is A now: ordinals 0 and 1 are 1b and 2b, never
        # 2b twice.
        uuid = lambda o: "GPU-a0000000-0000-0000-0000-0000000000%02x" % o
        gmap = os.path.join(tempfile.mkdtemp(dir=self.tmp), "gpu-map")
        with open(gmap, "w") as f:
            f.write(uuid(1) + "\n" + uuid(2) + "\n")  # B, C
        gpus = "0000:1B:00.0,0000:2B:00.0"
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake, NVSNAP_GPUSHARE_CTL_ON_CUDA_USE="1",
                   LD_PRELOAD=os.path.join(self.tmp, "libnvsnap_gpushare.so"), FAKE_GPUS=gpus, FAKE_UUID_BASE="1")
        w = subprocess.Popen([os.path.join(self.tmp, "rollback")], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(w.wait)
        self.addCleanup(w.kill)
        sel = selectors.DefaultSelector()
        sel.register(w.stdout, selectors.EVENT_READ)
        line = w.stdout.readline().strip() if sel.select(30) else "<nothing in 30 s>"
        sel.close()
        self.assertEqual(line, "ready", line)
        s = subprocess.run([self.tool, "--timeout-ms", "10000", "--gpu-map", gmap, "suspend", str(w.pid)],
                           capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, LD_LIBRARY_PATH=self.tmp, FAKE_GPUS=gpus))  # A, B
        out = s.stdout + s.stderr
        self.assertIn("suspend failed; rolled back, the workload runs as before", out)
        res, err = w.communicate("go\n", timeout=60)
        told = [l.split("] ", 1)[1] for l in err.splitlines() if "PCI bus IDs now" in l]
        self.assertEqual(told, ["the GPUs' PCI bus IDs now, by device ordinal (from nvsnap-gpu-suspend): "
                                "0000:1B:00.0 0000:2B:00.0"], out + res + err)

    def test_two_gpus_told_the_same_bus_id_are_not_matched_by_position(self):
        # Review of #3935 (P2): bus IDs by ordinal where two are the same
        # cannot both be right: fail closed, as for an unknown one.
        p = self.evid(None, topo="zsame", APP_GPUS="0000:1B:00.0,0000:2B:00.0",
                      APP_GPUBUS="0000:2B:00.0,0000:2b:00.0")
        self.assertEqual(p.returncode, 1, p.stdout + p.stderr)
        self.assertIn("restore: err RDMA device fake0 is not here, and the PCIe topology of this process's GPUs and RDMA "
                      "devices could not be read: cannot match it by position", p.stdout)
        self.assertIn("not known (two devices were told the same one)", p.stderr)

    def test_a_queue_pair_with_an_alternate_path_refuses_the_capture(self):
        # Review of #3935 (P3): its alternate port is not tracked.
        out = self.probe("paths", "alt")
        self.assertEqual((out["modify"], out["suspend"]), ("0", "-1"), self.probe_stdout)
        self.assertIn("it has an alternate path, or its port was set after INIT", self.probe_stdout)
        # The control: the same queue pair without one is captured.
        out = self.probe("paths", "plain")
        self.assertEqual((out["modify"], out["suspend"]), ("0", "0"), self.probe_stdout)

    def test_a_queue_pair_whose_port_is_set_after_init_refuses_the_capture(self):
        # Review of #3935 (P3): only the port at INIT is tracked.
        out = self.probe("paths", "late")
        self.assertEqual((out["modify"], out["suspend"]), ("0", "-1"), self.probe_stdout)
        self.assertIn("it has an alternate path, or its port was set after INIT", self.probe_stdout)

    def test_init_to_init_without_the_port_keeps_the_recorded_port(self):
        # Review of #3935 (P3): the port recorded at INIT is what a restore
        # checks and re-creates the queue pair on.
        out = self.probe("paths", "initinit")
        self.assertEqual((out["port_kept"], out["access"], out["modify"]), ("1", "4", "0"), self.probe_stdout)

    def test_a_ud_queue_pair_refuses_the_capture(self):
        # Review of #3935 (P3): an address handle (ibv_create_ah, not
        # wrapped) serves only UD queue pairs, which refuse the capture:
        # no AH port is used by a process that can be captured.
        out = self.probe("paths", "ud")
        if out.get("created") == "0":
            self.skipTest("the fake provider makes no UD queue pair")
        self.assertEqual(out["suspend"], "-1", self.probe_stdout)
        self.assertIn("NCCL uses a verbs object this library cannot re-create", self.probe_stdout)

    def test_tool_remap_with_an_incomplete_exchange_fails(self):
        # The GPU tool's own path (resume --fabric-map: fabmap, then
        # gpushare "remap <file>"), this test as the driver that merges the
        # nodes' lists. The first restore gets the whole list; the second
        # one's lacks a queue pair row and must fail, not connect with the
        # first restore's numbers.
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake, NVSNAP_GPUSHARE_CTL_ON_CUDA_USE="1",
                   LD_PRELOAD=os.path.join(self.tmp, "libnvsnap_gpushare.so"))
        w = subprocess.Popen([os.path.join(self.tmp, "rollback"), "clean"], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True)
        self.addCleanup(w.stdout.close)
        self.addCleanup(w.stdin.close)
        self.addCleanup(w.wait)
        self.addCleanup(w.kill)
        sel = selectors.DefaultSelector()
        sel.register(w.stdout, selectors.EVENT_READ)
        self.addCleanup(sel.close)

        def worker_line():
            return w.stdout.readline().strip() if sel.select(30) else "<nothing in 30 s>"

        self.assertEqual(worker_line(), "ready")
        try:
            with open("/proc/sys/kernel/yama/ptrace_scope") as f:
                if int(f.read()) > 1:
                    self.skipTest("Yama ptrace_scope above 1: the tool cannot freeze the worker")
        except FileNotFoundError:
            pass
        d = tempfile.mkdtemp(dir=self.tmp)
        tenv = dict(os.environ, LD_LIBRARY_PATH=self.tmp)  # a TOOL_SRC tool loads from its search path

        def cycle(edit):
            s = subprocess.run([self.tool, "suspend", str(w.pid)], capture_output=True, text=True, timeout=120, env=tenv)
            self.assertEqual(s.returncode, 0, s.stdout + s.stderr)
            # As the agent before a dump: the holder leaves the pid stopped
            # and exits, and "resume" then restores it itself.
            st = subprocess.run([self.tool, "stop", str(w.pid)], capture_output=True, text=True, timeout=60, env=tenv)
            self.assertEqual(st.returncode, 0, st.stdout + st.stderr)
            for name in ("in", "out"):  # the previous cycle's lists
                if os.path.exists(os.path.join(d, name)):
                    os.unlink(os.path.join(d, name))
            r = subprocess.Popen([self.tool, "--fabric-map", d, "resume", str(w.pid)], stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, text=True, env=tenv)
            self.addCleanup(r.kill)
            out = os.path.join(d, "out")
            for _ in range(600):
                if os.path.exists(out) or r.poll() is not None:
                    break
                time.sleep(0.1)
            if not os.path.exists(out):
                r.kill()
                self.fail("no %s: %s" % (out, r.communicate()[0]))
            with open(out) as f:
                lines = f.read().splitlines()
            with open(os.path.join(d, "in.tmp"), "w") as f:
                f.write("".join(x + "\n" for x in edit(lines)))
            os.rename(os.path.join(d, "in.tmp"), os.path.join(d, "in"))
            return r.wait(timeout=120), r.communicate()[0], lines

        rc, res, lines = cycle(lambda l: l)
        self.assertEqual(rc, 0, res)
        self.assertEqual(sum(x.startswith("ibvq:") for x in lines), 2, lines)
        w.stdin.write("go\n")
        w.stdin.flush()
        self.assertEqual(worker_line(), "written=1 data=ok", res)
        first_q = None

        def drop_first_queue_pair(l):
            nonlocal first_q
            first_q = next(x for x in l if x.startswith("ibvq:"))
            return [x for x in l if x != first_q]

        rc, res, _ = cycle(drop_first_queue_pair)
        self.assertNotEqual(rc, 0, "the second remap connected without a queue pair row:\n" + res)
        self.assertIn("remap failed; pids left SIGSTOPped", res)
        self.assertRegex(res, r"err the verbs exchange has no queue pair row for the peer of queue pair \d+ "
                              r"\(peer qpn %s\)" % first_q.split()[0].split(":")[2])

    def test_rdma_left_at_void_rolls_an_nccl_rank_back_and_it_runs_again(self):
        # P2-1 of the #4188 review: an NCCL rank (verbs fenced at quiesce,
        # released) opens an RDMA file after "release" answered and before
        # the freeze. "void"'s fence fails the capture (rdma-left), and the
        # tool rolls back: "release" succeeded, so "load" re-creates NCCL's
        # queue pairs and the rank runs again, as on main. It is not
        # condemned: the write goes through, and once the late file is
        # closed, a second capture and resume succeed.
        ack, notify = os.pipe()
        self.addCleanup(os.close, ack)
        self.addCleanup(os.close, notify)
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=self.fake, NVSNAP_GPUSHARE_CTL_ON_CUDA_USE="1",
                   LD_PRELOAD=os.path.join(self.tmp, "rdma", "libnvsnap_gpushare.so"),
                   LATE_PATH=os.path.join(self.tmp, "rdma", "ib", "uverbs9"), LATE_ACK=str(notify))
        w = subprocess.Popen([os.path.join(self.tmp, "rollback"), "clean"], env=env, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, pass_fds=(notify,))
        self.addCleanup(w.stdout.close)
        self.addCleanup(w.stdin.close)
        self.addCleanup(w.wait)
        self.addCleanup(w.kill)
        sel = selectors.DefaultSelector()
        sel.register(w.stdout, selectors.EVENT_READ)
        self.addCleanup(sel.close)

        def say(line):
            w.stdin.write(line + "\n")
            w.stdin.flush()
            return w.stdout.readline().strip() if sel.select(30) else "<nothing in 30 s>"

        self.assertEqual(w.stdout.readline().strip() if sel.select(30) else "", "ready")
        try:
            with open("/proc/sys/kernel/yama/ptrace_scope") as f:
                if int(f.read()) > 1:
                    self.skipTest("Yama ptrace_scope above 1: the tool cannot freeze the worker")
        except FileNotFoundError:
            pass
        tenv = dict(os.environ, LD_LIBRARY_PATH=self.tmp)
        s = subprocess.run([self.tool, "--timeout-ms", "10000", "suspend", str(w.pid)], capture_output=True, text=True,
                           timeout=120, env=dict(tenv, LATE_SIG=str(ack)), pass_fds=(ack,))
        out = s.stdout + s.stderr
        if s.returncode == 0:
            # An unexpected success leaves a holder tracing the worker.
            # Detach before cleanup kills the worker and waits for it.
            subprocess.run([self.tool, "resume", str(w.pid)], capture_output=True, timeout=120, env=tenv)
        self.assertNotEqual(s.returncode, 0, out)
        self.assertIn("err rdma-left: 1 RDMA device file(s) open", out)
        self.assertNotIn("cannot run again", out)
        self.assertIn('"outcome":"failed","source":"resumed","class":"release"', out)
        self.assertEqual(say("go"), "written=1 data=ok", out)
        self.assertEqual(say("closelate"), "closed")
        s = subprocess.run([self.tool, "--timeout-ms", "10000", "suspend", str(w.pid)], capture_output=True, text=True,
                           timeout=120, env=tenv)
        out = s.stdout + s.stderr
        self.assertEqual(s.returncode, 0, out)
        r = subprocess.run([self.tool, "resume", str(w.pid)], capture_output=True, text=True, timeout=120, env=tenv)
        self.assertEqual(r.returncode, 0, out + r.stdout + r.stderr)
        self.assertEqual(say("go"), "written=1 data=ok", r.stdout + r.stderr)

    def test_device_that_will_not_close_after_release_dooms_the_process(self):
        # Before, the release failed with the objects destroyed and the
        # device still open, and nothing kept the process from running on
        # (and every later capture refused). Now it is held for good.
        out = self.probe("closefail")
        self.assertNotEqual(out["suspend"], "0", out)
        self.assertEqual((out["doomed"], out["held"]), ("1", "1"), out)

    def test_queue_pair_left_by_a_failed_destroy_reaches_its_new_peer(self):
        out = self.probe("destroyfail")
        self.assertNotEqual(out["suspend"], "0", out)
        self.assertEqual((out["restore"], out["connect"]), ("0", "0"), out)
        self.assertEqual(out["completed"], "1", "a queue pair left by the release still targets its peer's old number")

    def test_receive_recorded_while_the_fence_waits_refuses_the_checkpoint(self):
        self.assertNotEqual(self.probe("sge5drain")["fence"], "0",
                            "a receive cut short while the fence waited for its call was checkpointed")

    def test_restore_picks_a_gid_of_the_same_roce_type(self):
        out = self.probe("roce_type")
        self.assertEqual(out["restore"], "0", out)
        self.assertEqual((out["sgid_a"], out["sgid_b"]), ("4", "4"),
                         "the restore took a GID of the same address family but another RoCE type: %s" % out)
        self.assertEqual(out["completed"], "1", out)

    def test_restore_reads_only_the_gids_queue_pairs_use(self):
        # NCCL read 24 entries; one is in use. The others are not searched
        # for on the new port (up to 256 reads each).
        out = self.probe("roce_type")
        self.assertEqual(out["restore"], "0", out)
        self.assertLess(int(out["restore_gid_queries"]), 16, out)

    def test_restore_without_a_gid_of_the_same_roce_type_is_refused(self):
        out = self.probe("roce_none")
        self.assertNotEqual(out["restore"], "0", "a restore with no GID of the captured RoCE type went on: %s" % out)
        self.assertEqual(out["restore_error"], "nomatch", out)
        # Pass 19: the device it opened and closed again is never handed
        # over as open (its numbers are closed by then, or another
        # thread's): the open and close are cancelled as a pair.
        self.assertEqual(out["open_on_closed_number"], "0", out)
        self.assertEqual(out["restore_opens"], "0", out)  # nothing handed over as open at all

    def test_restore_without_the_captured_gid_type_is_refused(self):
        out = self.probe("roce_unknown")
        self.assertNotEqual(out["restore"], "0", "a restore whose captured GID type is unknown went on: %s" % out)
        self.assertEqual(out["restore_error"], "unknown", out)

    def sysfs(self):
        root = tempfile.mkdtemp(dir=self.tmp)
        for d in ("fake0", "fake1"):
            os.makedirs(os.path.join(root, d, "ports/1/gid_attrs/types"))
        return root

    def test_restore_reads_the_gid_type_from_sysfs_without_the_query(self):
        # A libibverbs without _ibv_query_gid_ex: the types NCCL reads.
        out = self.probe("roce_type", NVSNAP_IBV_REAL_LIB=self.fake_old, FAKE_SYSFS=self.sysfs())
        self.assertEqual(tuple(out.get(k) for k in ("restore", "sgid_a", "sgid_b", "completed")), ("0", "4", "4", "1"), out)
        out = self.probe("roce_none", NVSNAP_IBV_REAL_LIB=self.fake_old, FAKE_SYSFS=self.sysfs())
        self.assertEqual(out.get("restore_error"), "nomatch", out)

    def test_restore_reads_the_gid_type_from_sysfs_when_the_query_fails(self):
        out = self.probe("roce_type", PROBE_GIDEX_FAIL="1", FAKE_SYSFS=self.sysfs())
        self.assertEqual(tuple(out.get(k) for k in ("restore", "sgid_a", "sgid_b", "completed")), ("0", "4", "4", "1"), out)

    def test_restore_on_an_infiniband_port_needs_no_type_query(self):
        out = self.probe("roce_ib", NVSNAP_IBV_REAL_LIB=self.fake_old, PROBE_IB="1")
        self.assertEqual(tuple(out.get(k) for k in ("restore", "sgid_a", "sgid_b", "completed")), ("0", "3", "3", "1"), out)

    def test_restore_without_the_query_or_sysfs_is_refused(self):
        out = self.probe("roce_type", NVSNAP_IBV_REAL_LIB=self.fake_old)
        self.assertNotEqual(out["restore"], "0", out)
        self.assertEqual(out["restore_error"], "unknown", out)

    def test_untracked_queue_pair_refuses_the_checkpoint(self):
        out = self.probe("noslot")
        self.assertEqual(out["created"], "1", out)
        self.assertNotEqual(out["fence"], "0", out)

    def test_open_without_a_wake_fails(self):
        out = self.probe("noeventfd")
        self.assertEqual((out["opened"], out["errno_set"], out["contexts"]), ("0", "1", "0"), out)

    def test_limit_app_reuses_a_wake_eventfds_number(self):
        """Documents a limit, asserts nothing: the wake that stops an async
        event wait is an eventfd the shim owns, in the app's table. An app
        that closes its number and reuses it can have a suspend write into,
        and NCCL's close of the device close, its own file. See
        docs/design/GPUSHARE.md, Known limits, "fd ownership (R1')"."""
        print("wake:", self.probe("wakereuse"))

if __name__ == "__main__":
    unittest.main(verbosity=2)
