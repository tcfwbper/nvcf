#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""libnvsnap_gpushare and libnvsnap_ibv never end the process they are in.

Both are preloaded (or loaded by NCCL) into the workload. Out of memory
for their own records, they used to abort(), or write through a NULL
pointer, and kill a workload that runs fine without them. Now the app's
call goes through as it would without the shim and the process is marked
not capturable for good ("err not capturable: shim_oom" at quiesce, so
the tool rolls back as for any refusal); a call whose result is unusable
without its record fails as the driver or verbs would out of memory; a
step of a capture session fails with a reply and changes nothing it could
not record.

No GPU and no NIC: probes compile the libraries' sources in, with realloc
(or calloc and malloc) made to fail on demand, over a stub libcuda and the
fake verbs of test_ibv. The test checks that, out of memory,

  * cuMemHostRegister goes through, and quiesce (also a later one) and a
    release that follows a successful quiesce refuse, gates open;
  * cuMemAlloc and cuMemHostAlloc fall back to the driver's own, which
    cuMemFree and cuMemFreeHost then free, and the process still answers
    on its control socket; a multicast object before any release goes to
    the app as the driver's handle; cuIpcGetMemHandle fails with
    OUT_OF_MEMORY rather than hand out a key no importer would find; an
    unrecorded import is unbound through its live handle;
  * after a release (handle values of ours) cuMemCreate, cuMemRetain and
    cuMemImport are undone and fail with OUT_OF_MEMORY;
  * "release" saves no allocation it could not record, "load" creates
    none, and "remap" fails on a fabric map that cannot be read whole
    (each through its command handler);
  * NCCL's verbs objects are created and used as without the library,
    except a receive that cannot be recorded, which is refused whole
    (ENOMEM); an
    async event reaches NCCL as its shadow (a spare record), or as the
    real object once the spares run out, and every ack reaches the real
    object; a context that cannot be recorded still counts, so gpushare
    fences; the fence refuses with shim_oom; a fence that cannot keep NCCL's completions refuses
    without polling them, so none is lost; the translation tables, the
    peer table and the queue pair slots fail with -1 instead of aborting;

and, with the real libraries preloaded:

  * a process whose record fails runs on and answers quiesce on its
    control socket with shim_oom;
  * a child that uses no CUDA, and an nvidia-smi-like child (NVML-style
    driver ioctls, libcuda looked up by dlsym), run as without the shim.

Run: python3 -I tests/gpushare/host/test_no_abort.py
(CUDA_INC names the directory with cuda.h, IBV_INC the one with
infiniband/verbs.h; defaults /usr/local/cuda/include and /usr/include.
GPUSHARE_SRC names another source directory to build instead: negative
controls.)
"""

import os
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("GPUSHARE_SRC") or os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")
IBV_INC = os.environ.get("IBV_INC", "/usr/include")
sys.path.insert(0, HERE)

# cuMemGetAllocationPropertiesFromHandle, typed from the cuda.h the shim
# is built with: it writes the caller's CUmemAllocationProp and no more.
STUB_PROP = r"""
#include <cuda.h>
CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *p, CUmemGenericAllocationHandle h)
{
    (void)h;
    *p = (CUmemAllocationProp){ .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
    return CUDA_SUCCESS;
}
"""

# A driver that succeeds, hands out distinct handles and counts what it
# was asked to create and free.
STUB = r"""
#include <stdlib.h>
#include <string.h>
typedef int CUresult;
typedef unsigned long long H;
int stub_creates, stub_releases, stub_unmaps, stub_allocs, stub_host_allocs, stub_host_unregs, stub_imports;
static H next_h = 0x1000;
CUresult cuInit(unsigned f) { (void)f; return 0; }
CUresult cuGetErrorName(CUresult r, const char **s) { (void)r; *s = "stub"; return 0; }
CUresult cuGetErrorString(CUresult r, const char **s) { (void)r; *s = "stub"; return 0; }
CUresult cuDeviceGetCount(int *n) { *n = 1; return 0; }
CUresult cuDevicePrimaryCtxGetState(int d, unsigned *f, int *a) { (void)d; *f = 0; *a = 1; return 0; }
CUresult cuDevicePrimaryCtxRetain(void **c, int d) { (void)d; *c = (void *)1; return 0; }
CUresult cuDevicePrimaryCtxRelease(int d) { (void)d; return 0; }
CUresult cuDevicePrimaryCtxRelease_v2(int d) { (void)d; return 0; }
CUresult cuCtxPushCurrent(void *c) { (void)c; return 0; }
CUresult cuCtxPushCurrent_v2(void *c) { (void)c; return 0; }
CUresult cuCtxPopCurrent(void **c) { *c = (void *)1; return 0; }
CUresult cuCtxPopCurrent_v2(void **c) { *c = (void *)1; return 0; }
CUresult cuCtxGetDevice(int *d) { *d = 0; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuMemHostRegister_v2(void *p, size_t s, unsigned f) { (void)p; (void)s; (void)f; return 0; }
CUresult cuMemHostUnregister(void *p) { (void)p; stub_host_unregs++; return 0; }
CUresult cuMemHostAlloc(void **p, size_t s, unsigned f) { (void)f; *p = malloc(s); stub_host_allocs++; return 0; }
CUresult cuMemHostGetDevicePointer_v2(H *d, void *p, unsigned f) { (void)f; *d = (H)p; return 0; }
CUresult cuMemCreate(H *h, size_t s, const void *p, unsigned long long f)
{ (void)s; (void)p; (void)f; *h = next_h++; stub_creates++; return 0; }
CUresult cuMulticastCreate(H *h, const void *p) { (void)p; *h = next_h++; stub_creates++; return 0; }
int stub_fail_unmap, stub_fail_release, stub_fail_afree;  /* the next n such calls fail */
CUresult cuMemRelease(H h) { (void)h; if (stub_fail_release) return stub_fail_release--, 2; stub_releases++; return 0; }
CUresult cuMemRetainAllocationHandle(H *h, void *a) { (void)a; *h = next_h++; return 0; }
CUresult cuMemImportFromShareableHandle(H *h, void *os, int t) { (void)os; (void)t; *h = next_h++; stub_imports++; return 0; }
CUresult cuMemGetAllocationGranularity(size_t *g, const void *p, int o) { (void)p; (void)o; *g = 2 << 20; return 0; }
CUresult cuMemAddressReserve(H *va, size_t s, size_t a, H addr, unsigned long long f)
{ static H next = 0x7f0000000000ULL; (void)a; (void)addr; (void)f; *va = next; next += s; return 0; }
int stub_afrees;
CUresult cuMemAddressFree(H va, size_t s) { (void)va; (void)s; if (stub_fail_afree) return stub_fail_afree--, 2; stub_afrees++; return 0; }
CUresult cuMemMap(H va, size_t s, size_t o, H h, unsigned long long f) { (void)va; (void)s; (void)o; (void)h; (void)f; return 0; }
CUresult cuMemUnmap(H va, size_t s) { (void)va; (void)s; if (stub_fail_unmap) return stub_fail_unmap--, 2; stub_unmaps++; return 0; }
CUresult cuMemSetAccess(H va, size_t s, const void *d, size_t n) { (void)va; (void)s; (void)d; (void)n; return 0; }
CUresult cuMemGetAccess(unsigned long long *f, const void *l, H va) { (void)l; (void)va; *f = 3; return 0; }
CUresult cuMemcpyDtoH_v2(void *d, H s, size_t n) { (void)s; memset(d, 0, n); return 0; }
CUresult cuMemcpyHtoD_v2(H d, const void *s, size_t n) { (void)d; (void)s; (void)n; return 0; }
CUresult cuMemcpyDtoD_v2(H d, H s, size_t n) { (void)d; (void)s; (void)n; return 0; }
CUresult cuMemAlloc_v2(H *p, size_t s) { (void)s; *p = 0xA0000000ULL; stub_allocs++; return 0; }
H stub_freed; void *stub_freed_host;
CUresult cuMemFree_v2(H p) { stub_freed = p; return 0; }
CUresult cuMemFreeHost(void *p) { stub_freed_host = p; free(p); return 0; }
int open(const char *, int, ...);
CUresult cuMemExportToShareableHandle(void *sh, H h, int t, unsigned long long f)
{ (void)h; (void)t; (void)f; *(int *)sh = open("/dev/null", 0); return 0; }
H stub_unbound;
CUresult cuMulticastUnbind(H mc, int d, size_t o, size_t s) { (void)d; (void)o; (void)s; stub_unbound = mc; return 0; }
int stub_binds;
CUresult cuMulticastBindMem(H mc, size_t mo, H m, size_t o, size_t s, unsigned long long f)
{ (void)mc; (void)mo; (void)m; (void)o; (void)s; (void)f; stub_binds++; return 0; }
"""

# libnvsnap_gpushare's source, with realloc failing while fail_realloc is set.
GPROBE = r"""
#define _GNU_SOURCE
#include <stdlib.h>
static int fail_realloc;
static void *probe_realloc(void *p, size_t n) { return fail_realloc ? NULL : realloc(p, n); }
#define realloc probe_realloc
#include "gpushare.c"
#undef realloc
#include <sys/wait.h>

extern int stub_creates, stub_releases, stub_unmaps, stub_allocs, stub_host_allocs, stub_host_unregs, stub_imports,
    stub_binds;
extern unsigned long long stub_unbound, stub_freed;
extern int stub_fail_unmap, stub_fail_release, stub_fail_afree, stub_afrees;
extern void *stub_freed_host;
static char rep[GPUSHARE_REPLY_MAX];
static const char *word(const char *r) { return !strncmp(r, "err not capturable: shim_oom", 28) ? "shim_oom" : r; }
/* Through the control socket, as the tool asks: -1 if there is none. */
static int ask(const char *what)
{
    rep[0] = 0;
    return request(getpid(), what, -1, rep, sizeof(rep), NULL);
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    static char buf[2][8192];
    CUmemAllocationProp prop = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                 .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
    if (!strcmp(c, "control")) {  /* nothing fails: the stub quiesces */
        CUresult r = w_host_reg(buf[0], sizeof(buf[0]), 0);
        do_quiesce(rep, sizeof(rep));
        printf("reg=%d quiesce=%s\n", r, rep);
        gate_open();
        return 0;
    }
    if (!strcmp(c, "pendmap") || !strcmp(c, "pendbind")) {
        /* Pass 17 (P1): only the first pending-record allocation fails
         * (every other table this call writes has room). The call goes
         * through, nothing looks up the record it never made, and the
         * process is not capturable. */
        CUmemGenericAllocationHandle h = 0, mh = 0;
        CUdeviceptr va = 0x7c0000000000ULL;
        CUmulticastObjectProp q = { .numDevices = 1, .size = 2 << 20 };
        if (w_mem_create(&h, 2 << 20, &prop, 0)) return 3;
        if (!strcmp(c, "pendbind") && w_mc_create(&mh, &q)) return 3;
        if (n_pends || RESERVE(vops, 4) || RESERVE(maps, 4) || RESERVE(lmaps, 4) || RESERVE(mcbinds, 4) ||
            RESERVE(xregs, 4) || RESERVE(rtns, 4))
            return 3;
        fail_realloc = 1;
        CUresult r = !strcmp(c, "pendmap") ? w_map(va, 2 << 20, 0, h, 0) : w_mc_bind_mem(mh, 0, h, 0, 2 << 20, 0);
        fail_realloc = 0;
        int u = untracked;
        do_quiesce(rep, sizeof(rep));
        printf("call=%d untracked=%d pends=%d lmaps=%d mcbinds=%d binds=%d quiesce=%s closed=%d%d\n", r, u, n_pends,
               n_lmaps, n_mcbinds, stub_binds, word(rep), lgate.closed, mgate.closed);
        return 0;
    }
    if (!strcmp(c, "hostreg")) {
        fail_realloc = 1;
        CUresult r = w_host_reg(buf[0], sizeof(buf[0]), 0);
        fail_realloc = 0;
        do_quiesce(rep, sizeof(rep));
        printf("reg=%d quiesce=%s closed=%d%d\n", r, word(rep), lgate.closed, mgate.closed);
        r = w_host_reg(buf[1], sizeof(buf[1]), 0);  /* recorded: still not capturable */
        do_quiesce(rep, sizeof(rep));
        printf("reg2=%d quiesce2=%s closed2=%d%d\n", r, word(rep), lgate.closed, mgate.closed);
        return 0;
    }
    if (!strcmp(c, "release")) {
        /* Quiesced; then a call of the app (its first multicast object)
         * is not recorded. */
        w_host_reg(buf[0], sizeof(buf[0]), 0);
        do_quiesce(rep, sizeof(rep));
        printf("quiesce=%s\n", rep);
        CUmemGenericAllocationHandle h = 0;
        CUmulticastObjectProp q = { .numDevices = 1, .size = 2 << 20 };
        fail_realloc = 1;
        CUresult r = w_mc_create(&h, &q);
        fail_realloc = 0;
        do_release(rep, sizeof(rep), NULL);
        printf("reg=%d release=%s unregs=%d virt=%d\n", r, word(rep), stub_host_unregs, virt);
        return 0;
    }
    if (!strcmp(c, "alloc")) {
        CUdeviceptr d = 0;
        fail_realloc = 1;
        CUresult r = w_alloc(&d, 4 << 20);
        fail_realloc = 0;
        printf("alloc=%d driver=%d driver_allocs=%d creates=%d releases=%d unmaps=%d vallocs=%d\n", r,
               d == 0xA0000000ULL, stub_allocs, stub_creates, stub_releases, stub_unmaps, n_vallocs);
        /* The first allocation: the refusal needs the control socket. */
        int a = ask("quiesce");
        printf("ctl=%d quiesce=%s\n", a, word(rep));
        CUresult f = w_free(d);  /* the driver's own free gets it */
        printf("free=%d driver_freed=%d\n", f, stub_freed == d);
        return 0;
    }
    if (!strcmp(c, "freeretry")) {
        /* One step of a VMM free fails (argv[2]); the app retries. */
        CUdeviceptr d = 0;
        CUresult r = w_alloc(&d, 4 << 20);
        int u0 = stub_unmaps, r0 = stub_releases;
        const char *step = argc > 2 ? argv[2] : "";
        if (!strcmp(step, "unmap")) stub_fail_unmap = 1;
        if (!strcmp(step, "release")) stub_fail_release = 1;
        if (!strcmp(step, "afree")) stub_fail_afree = 1;
        CUresult f1 = w_free(d);
        do_quiesce(rep, sizeof(rep));
        printf("quiesce_refused=%d\n", !strncmp(rep, "err", 3));
        gate_open();
        CUresult f2 = w_free(d);
        printf("alloc=%d free1=%d free2=%d legacy=%d unmaps=%d releases=%d afrees=%d\n", r, f1, f2, stub_freed == d,
               stub_unmaps - u0, stub_releases - r0, stub_afrees);
        return 0;
    }
    if (!strcmp(c, "hostalloc")) {
        void *p = NULL;
        fail_realloc = 1;
        CUresult r = w_host_alloc(&p, 4096, 0);
        fail_realloc = 0;
        printf("hostalloc=%d driver_host_allocs=%d unregs=%d hregs=%d\n", r, stub_host_allocs, stub_host_unregs, n_hregs);
        int a = ask("quiesce");
        printf("ctl=%d quiesce=%s\n", a, word(rep));
        CUresult f = w_free_host(p);
        printf("free=%d driver_freed=%d\n", f, p && stub_freed_host == p);
        return 0;
    }
    if (!strcmp(c, "export")) {
        /* One export already listed (room for more); the next one's id
         * cannot be recorded. Its release must still close the copy. */
        CUmemGenericAllocationHandle h1, h2;
        CUdeviceptr va = 0x7c0000000000ULL;
        int fd1 = -1, fd2 = -1;
        if (w_mem_create(&h1, 2 << 20, &prop, 0) || w_mem_create(&h2, 2 << 20, &prop, 0) || w_map(va, 2 << 20, 0, h2, 0) ||
            w_export(&fd1, h1, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) || n_exps != 1 || n_xregs)
            return 3;
        fail_realloc = 1;
        CUresult r = w_export(&fd2, h2, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
        fail_realloc = 0;
        int listed = n_exps;
        w_unmap(va, 2 << 20);
        w_release(h2);
        printf("export=%d listed=%d after_release=%d\n", r, listed, n_exps);
        return 0;
    }
    if (!strcmp(c, "lease")) {
        /* A holder quiesces; a record is lost; its release refuses with
         * nothing changed (no verbs); it exits without a rollback. */
        start_ctl();
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (!k) {
            char b, r2[256] = "";
            int ok = request(getppid(), "hold", -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok held");
            ok = ok && request(getppid(), "quiesce", -1, r2, sizeof(r2), NULL) == 0 && !strncmp(r2, "ok", 2);
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            ok = request(getppid(), "release", -1, r2, sizeof(r2), NULL) == 0 && !strncmp(word(r2), "shim_oom", 8);
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        char a = 0, b = 0;
        if (read(up[0], &a, 1) != 1) return 4;
        CUmemGenericAllocationHandle h = 0;
        CUmulticastObjectProp q = { .numDevices = 1, .size = 2 << 20 };
        fail_realloc = 1;
        w_mc_create(&h, &q);
        fail_realloc = 0;
        if (write(down[1], "x", 1) != 1 || read(up[0], &b, 1) != 1) return 5;
        /* gate_open (the control thread) writes lgate.closed under gate_mu. */
        pthread_mutex_lock(&gate_mu);
        int closed_alive = lgate.closed;
        pthread_mutex_unlock(&gate_mu);
        if (write(down[1], "x", 1) != 1) return 6;
        waitpid(k, NULL, 0);
        int closed = 1;
        for (int i = 0; i < 300; i++) {
            pthread_mutex_lock(&gate_mu);
            closed = lgate.closed;
            pthread_mutex_unlock(&gate_mu);
            if (!closed) break;
            usleep(10000);
        }
        printf("quiesced=%c refused=%c closed_while_alive=%d closed_after_exit=%d\n", a, b, closed_alive, closed);
        return 0;
    }
    if (!strcmp(c, "ipcget")) {
        /* An allocation of ours; its IPC key cannot be recorded. */
        CUdeviceptr d = 0;
        if (w_alloc(&d, 4 << 20) || !n_vallocs) return 3;
        CUipcMemHandle hd;
        fail_realloc = 1;
        CUresult r = w_ipc_get(&hd, d);
        fail_realloc = 0;
        printf("ipcget=%d xregs=%d\n", r, n_xregs);
        return 0;
    }
    if (!strcmp(c, "unbind")) {
        /* After a release, an import bound to a multicast object without a
         * record of it as one (imp_to_mc out of memory). */
        virt = 1;
        CUmemGenericAllocationHandle h = 0;
        int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (w_import(&h, (void *)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) || n_imps != 1) return 3;
        CUresult r = w_mc_unbind(h, 0, 0, 2 << 20);
        printf("unbind=%d app_value=%d live=%d\n", r, h != imps[0].cur_h, stub_unbound == imps[0].cur_h);
        return 0;
    }
    if (!strcmp(c, "mcplain")) {  /* before any release: the driver's handle */
        CUmemGenericAllocationHandle h = 0;
        CUmulticastObjectProp q = { .numDevices = 1, .size = 2 << 20 };
        fail_realloc = 1;
        CUresult r = w_mc_create(&h, &q);
        fail_realloc = 0;
        printf("mc=%d driver_handle=%d releases=%d\n", r, h >= 0x1000 && h < 0x2000, stub_releases);
        do_quiesce(rep, sizeof(rep));
        printf("quiesce=%s\n", word(rep));
        return 0;
    }
    if (!strcmp(c, "virt_create") || !strcmp(c, "virt_retain") || !strcmp(c, "virt_import")) {
        virt = 1;  /* as after a release: the app gets values of ours */
        CUmemGenericAllocationHandle h = 0;
        CUresult r;
        int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
        fail_realloc = 1;
        if (!strcmp(c, "virt_create")) r = w_mem_create(&h, 2 << 20, &prop, 0);
        else if (!strcmp(c, "virt_retain")) r = w_retain(&h, (void *)0x7f0000000000ULL);
        else r = w_import(&h, (void *)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        fail_realloc = 0;
        printf("r=%d releases=%d\n", r, stub_releases);
        return 0;
    }
    if (!strcmp(c, "verifyoom")) {
        /* NVSNAP_GPUSHARE_VERIFY=1: quiesce's verify log registers every
         * mapping of the app's own memory; no memory for that record must
         * refuse this quiesce, not answer ok. */
        CUmemGenericAllocationHandle h;
        CUdeviceptr va = 0x7e0000000000ULL;
        if (w_mem_create(&h, 2 << 20, &prop, 0) || w_map(va, 2 << 20, 0, h, 0)) return 3;
        setenv("NVSNAP_GPUSHARE_VERIFY", "1", 1);
        int before = untracked;
        fail_realloc = 1;
        do_quiesce(rep, sizeof(rep));
        fail_realloc = 0;
        printf("before=%d untracked=%d xregs=%d quiesce=%s closed=%d%d\n", before, untracked, n_xregs, word(rep),
               lgate.closed, mgate.closed);
        return 0;
    }
    if (!strcmp(c, "xdrop")) {
        /* An allocation of the app, mapped: "release" saves and frees it. */
        CUmemGenericAllocationHandle h;
        CUdeviceptr va = 0x7e0000000000ULL;
        if (w_mem_create(&h, 2 << 20, &prop, 0) || w_map(va, 2 << 20, 0, h, 0)) return 3;
        do_quiesce(rep, sizeof(rep));
        if (strncmp(rep, "ok", 2)) return 3;
        int unmaps = stub_unmaps, releases = stub_releases;
        fail_realloc = 1;
        do_release(rep, sizeof(rep), NULL);
        fail_realloc = 0;
        printf("unmapped=%d released=%d xdrops=%d reply=%s\n", stub_unmaps - unmaps, stub_releases - releases, n_xdrops,
               !strncmp(rep, "err", 3) ? "err" : rep);
        return 0;
    }
    if (!strcmp(c, "load")) {
        /* One saved allocation of the app; "load" must not create it. */
        struct xdrop x;
        memset(&x, 0, sizeof(x));
        x.va = x.sv.va = 0x7d0000000000ULL;
        x.size = x.sv.size = 4096;
        x.old = 0x99;
        x.prop = prop;
        x.numa = -1;
        x.sv.save = calloc(1, 4096);
        x.sv.dropped = 1;
        xdrops = malloc(sizeof(x));
        xdrops[0] = x;
        n_xdrops = cap_xdrops = 1;
        /* rel: the app released its handle: no swap is needed. swapped: a
         * swap already translates it (full vector): none new is needed. */
        const char *v = argv[2] ? argv[2] : "";
        xdrops[0].app_rel = !strcmp(v, "rel");
        if (!strcmp(v, "swapped")) {
            swaps = malloc(sizeof(*swaps));
            swaps[0] = (struct swap){ 0x5000, x.old, 0, 0 };
            n_swaps = cap_swaps = 1;
        }
        rep[0] = 0;
        fail_realloc = 1;
        do_load(rep, sizeof(rep), NULL);
        fail_realloc = 0;
        printf("creates=%d xdrops=%d swaps=%d reply=%s swap_moved=%d\n", stub_creates, n_xdrops, n_swaps,
               strstr(rep, "out of memory") ? "oom" : !strncmp(rep, "ok", 2) ? "ok" : rep,
               n_swaps == 1 && swaps[0].cur_h != 0x99);
        return 0;
    }
    if (!strcmp(c, "fabload")) {
        /* After a release: a fabric export of an allocation of the app,
         * mapped before the checkpoint. "load" replaces the memory and
         * exports it again; with no room to list the new export (argv[2]
         * "oom"), it must leave the memory as it is. */
        CUmemGenericAllocationHandle h;
        CUdeviceptr va = 0x7b0000000000ULL;
        CUmemFabricHandle fh;
        if (w_mem_create(&h, 2 << 20, &prop, 0) || w_map(va, 2 << 20, 0, h, 0) ||
            w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0) || n_fexps != 1 || !fexps[0].id || n_lmaps != 1)
            return 3;
        lmaps[0].ckpt = 1;  /* pre-checkpoint: taken by the checkpoint */
        CUmemGenericAllocationHandle before = lmaps[0].h;
        int creates = stub_creates;
        int freed = argv[2] && !strcmp(argv[2], "freed");  /* unmapped: its id is gone, nothing to export */
        if (freed && (w_unmap(va, 2 << 20) || n_lmaps)) return 3;
        int oom = argv[2] && (!strcmp(argv[2], "oom") || freed);
        if (argv[2] && !strcmp(argv[2], "swapfull")) {
            /* The app's value already stands for this allocation (a swap,
             * not retained): replace_alloc moves that swap and appends
             * none, so a full swap table must not stop it. Room for the
             * export's listing; the swap table exactly full. */
            if (RESERVE(pubs, 1)) return 3;
            PUSH(swaps, ((struct swap){ before + 0x777, before, 0, 0 }));
            while (n_swaps < cap_swaps) PUSH(swaps, ((struct swap){ 1, 1, 0, 0 }));
            oom = 1;
        }
        rep[0] = 0;
        fail_realloc = oom;
        do_load(rep, sizeof(rep), NULL);
        fail_realloc = 0;
        printf("replaced=%d same_handle=%d pubs=%d reply=%s\n", stub_creates - creates, n_lmaps && lmaps[0].h == before, n_pubs,
               strstr(rep, "out of memory") ? "oom" : !strncmp(rep, "ok", 2) ? "ok" : rep);
        return 0;
    }
    if (!strcmp(c, "fabmap")) {
        char path[] = "/tmp/fabmapXXXXXX";
        FILE *f = fdopen(mkstemp(path), "w");
        for (int i = 0; i < 2; i++) {
            for (int k = 0; k < 2; k++) {
                for (int j = 0; j < 64; j++) fprintf(f, "%02x", i * 2 + k + 1);
                fputc(k ? '\n' : ' ', f);
            }
        }
        fclose(f);
        rep[0] = 0;
        fail_realloc = 1;
        do_remap(rep, sizeof(rep), path);
        fail_realloc = 0;
        unlink(path);
        printf("entries=%d reply=%s\n", n_fmap, strstr(rep, "out of memory") ? "oom" : rep);
        return 0;
    }
    printf("unknown case %s\n", c);
    return 2;
}
"""

# libnvsnap_ibv's source over the fake verbs, with realloc (fail_realloc)
# or calloc and malloc (fail_calloc) failing on demand.
IPROBE = r"""
#define _GNU_SOURCE
#include <stdlib.h>
static int fail_realloc, fail_calloc;
static void *probe_realloc(void *p, size_t n) { return fail_realloc ? NULL : realloc(p, n); }
static void *probe_calloc(size_t a, size_t b) { return fail_calloc ? NULL : calloc(a, b); }
static void *probe_malloc(size_t n) { return fail_calloc ? NULL : malloc(n); }
#define realloc probe_realloc
#define calloc probe_calloc
#define malloc probe_malloc
#include "nvsnap_ibv.c"
#undef realloc
#undef calloc
#undef malloc
#ifndef SPARE_UNACKED
#define SPARE_UNACKED 64  /* a library without spare records (negative control) */
static int n_spare_unacked_of(void) { return -1; }
#else
static int n_spare_unacked_of(void) { return n_spare_unacked; }
#endif
static void *ack_later(void *e)
{
    usleep(300000);
    ibv_ack_async_event(e);
    return NULL;
}
/* map_put's result; 0 from a library whose map_put returns nothing (it
 * aborts instead: the negative control builds against one). */
#define PUT(m, k, v) __builtin_choose_expr(__builtin_types_compatible_p(__typeof__(map_put(m, k, v)), int), \
                                           map_put(m, k, v), (map_put(m, k, v), 0))

static char rep[256];
static struct ibv_context *ctx;
static struct ibv_pd *pd;
static struct ibv_cq *cq;
static struct ibv_qp *qa, *qb;
static struct ibv_mr *mr;
static char buf[64];

/* As NCCL: a context, a registration, a completion queue and two queue
 * pairs connected to each other. */
static int up(void)
{
    int nd;
    struct ibv_device **l = ibv_get_device_list(&nd);
    if (!l || !(ctx = ibv_open_device(l[0]))) return -1;
    if (!(pd = ibv_alloc_pd(ctx))) return -1;
    if (!(mr = ibv_reg_mr(pd, buf, sizeof(buf), IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE))) return -1;
    if (!(cq = ibv_create_cq(ctx, 64, NULL, NULL, 0))) return -1;
    struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                   .cap = { .max_send_wr = 16, .max_recv_wr = 16, .max_send_sge = 1, .max_recv_sge = 1 } };
    if (!(qa = ibv_create_qp(pd, &ia)) || !(qb = ibv_create_qp(pd, &ia))) return -1;
    union ibv_gid gid;
    if (ibv_query_gid(ctx, 1, 3, &gid)) return -1;
    struct ibv_port_attr pa;
    if ((ibv_query_port)(ctx, 1, (struct _compat_ibv_port_attr *)&pa)) return -1;
    struct ibv_qp *pair[2][2] = { { qa, qb }, { qb, qa } };
    for (int i = 0; i < 2; i++) {
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        struct ibv_qp_attr y = { .qp_state = IBV_QPS_RTR, .dest_qp_num = pair[i][1]->qp_num,
                                 .ah_attr = { .is_global = 1, .dlid = pa.lid, .port_num = 1,
                                              .grh = { .dgid = gid, .sgid_index = 3 } } };
        struct ibv_qp_attr z = { .qp_state = IBV_QPS_RTS };
        if (ibv_modify_qp(pair[i][0], &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) ||
            ibv_modify_qp(pair[i][0], &y, IBV_QP_STATE | IBV_QP_AV | IBV_QP_DEST_QPN) ||
            ibv_modify_qp(pair[i][0], &z, IBV_QP_STATE))
            return -1;
    }
    return 0;
}

static int write_signaled(uint64_t id)
{
    struct ibv_sge sg = { (uintptr_t)buf, 4, mr->lkey };
    struct ibv_send_wr w = { .wr_id = id, .sg_list = &sg, .num_sge = 1, .opcode = IBV_WR_RDMA_WRITE,
                             .send_flags = IBV_SEND_SIGNALED, .wr = { .rdma = { (uintptr_t)buf + 32, mr->rkey } } }, *b;
    return qa->context->ops.post_send(qa, &w, &b);
}

static const char *word(const char *r) { return !strncmp(r, "err not capturable: shim_oom", 28) ? "shim_oom" : r; }

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    if (!strcmp(c, "control")) {  /* nothing fails: the fake fences */
        int u = up();
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        printf("up=%d fence=%d reply=%s\n", u, f, rep);
        return 0;
    }
    if (!strcmp(c, "create")) {
        /* Every record fails: NCCL's objects work as without the library. */
        fail_realloc = 1;
        int u = up();
        struct ibv_recv_wr rw = { .wr_id = 5 }, *rb;
        int pr = qb ? qb->context->ops.post_recv(qb, &rw, &rb) : -1;
        int ps = qa ? write_signaled(7) : -1;
        fail_realloc = 0;
        struct ibv_wc wc[4];
        int got = cq ? cq->context->ops.poll_cq(cq, 4, wc) : -1;
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        struct ibv_device_attr da;
        int q = ibv_query_device(ctx, &da);  /* not held after the refusal */
        printf("up=%d post_recv=%d post_send=%d polled=%d fence=%d reply=%s query_after=%d\n", u, pr, ps, got, f,
               word(rep), q);
        return 0;
    }
    if (!strcmp(c, "event")) {
        if (up()) return 3;
        fakes_raise(((struct vqp *)qa)->real);
        struct ibv_async_event ev;
        fail_realloc = 1;
        int r = ibv_get_async_event(ctx, &ev);
        fail_realloc = 0;
        int as_shadow = ev.element.qp == qa;
        ibv_ack_async_event(&ev);
        int un = unacked_count();
        /* The fake refuses (EBUSY) to destroy a queue pair with an event not
         * acknowledged. */
        int d = ibv_destroy_qp(qa);
        printf("get=%d as_shadow=%d unacked=%d destroy=%d marked=%d\n", r, as_shadow, un, d, unsupported);
        return 0;
    }
    if (!strcmp(c, "untracked_event")) {
        /* 13th review: a queue pair and a completion queue whose records
         * fail, then an async event on the queue pair. NCCL must get the
         * object it created, never the provider's, and can then use it. */
        if (up()) return 3;
        struct ibv_qp_init_attr ia = { .send_cq = cq, .recv_cq = cq, .qp_type = IBV_QPT_RC,
                                       .cap = { .max_send_wr = 4, .max_recv_wr = 4, .max_send_sge = 1, .max_recv_sge = 1 } };
        fail_realloc = 1;
        struct ibv_qp *qc = ibv_create_qp(pd, &ia);
        struct ibv_cq *cc = ibv_create_cq(ctx, 16, NULL, NULL, 0);
        fail_realloc = 0;
        if (!qc || !cc) return 3;
        struct ibv_async_event ev;
        fakes_raise(((struct vqp *)qc)->real);
        int r = ibv_get_async_event(ctx, &ev);
        int qp_shadow = ev.element.qp == qc;
        printf("get=%d qp_shadow=%d\n", r, qp_shadow);
        fflush(stdout);
        struct ibv_qp_attr x = { .qp_state = IBV_QPS_INIT, .port_num = 1, .qp_access_flags = IBV_ACCESS_REMOTE_WRITE };
        int m = ibv_modify_qp(ev.element.qp, &x, IBV_QP_STATE | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS);
        ibv_ack_async_event(&ev);
        printf("modify=%d destroy=%d\n", m, ibv_destroy_qp(qc));
        return 0;
    }
    if (!strcmp(c, "events")) {
        /* More events outstanding than spare records. */
        if (up()) return 3;
        struct ibv_async_event ev[SPARE_UNACKED + 1];
        int shadows = 0, r = 0;
        fail_realloc = 1;
        for (int i = 0; i <= SPARE_UNACKED; i++) {
            fakes_raise(((struct vqp *)qa)->real);
            r |= ibv_get_async_event(ctx, &ev[i]);
            shadows += ev[i].element.qp == qa;
        }
        fail_realloc = 0;
        int last_real = ev[SPARE_UNACKED].element.qp == ((struct vqp *)qa)->real;
        for (int i = 0; i <= SPARE_UNACKED; i++) ibv_ack_async_event(&ev[i]);
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        int un = unacked_count();
        int d = ibv_destroy_qp(qa);
        printf("get=%d shadows=%d last_real=%d unacked=%d fence=%d reply=%s destroy=%d\n", r, shadows, last_real, un, f,
               word(rep), d);
        return 0;
    }
    if (!strcmp(c, "spare_suspend")) {
        /* An event on a spare record, not acknowledged: the suspend waits
         * for it (2 s), then refuses; acknowledged during the wait
         * (argv[2] "ack"), it goes on. */
        if (up()) return 3;
        fakes_raise(((struct vqp *)qa)->real);
        static struct ibv_async_event ev;
        fail_realloc = 1;
        int r = ibv_get_async_event(ctx, &ev);
        fail_realloc = 0;
        int spare = n_spare_unacked_of();
        pthread_t t;
        if (argc > 2 && !strcmp(argv[2], "ack")) pthread_create(&t, NULL, ack_later, &ev);
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        int s = nvsnap_ibv_suspend(rep, sizeof(rep));
        if (argc > 2 && !strcmp(argv[2], "ack")) pthread_join(t, NULL);
        printf("get=%d spare=%d fence=%d suspend=%d reply=%s\n", r, spare, f, s,
               strstr(rep, "acknowledge") ? "unacked" : !strncmp(rep, "ok", 2) ? "ok" : rep);
        return 0;
    }
    if (!strcmp(c, "ctx")) {
        /* The first context cannot be recorded: gpushare must still fence. */
        int nd;
        struct ibv_device **l = ibv_get_device_list(&nd);
        fail_realloc = 1;
        ctx = l ? ibv_open_device(l[0]) : NULL;
        fail_realloc = 0;
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        printf("open=%d count=%d fence=%d reply=%s\n", ctx != NULL, nvsnap_ibv_count(), f, word(rep));
        return 0;
    }
    if (!strcmp(c, "held")) {
        /* A completion NCCL has not polled when the fence runs. */
        if (up() || write_signaled(7)) return 3;
        fail_realloc = 1;
        int f = nvsnap_ibv_fence(rep, sizeof(rep));
        fail_realloc = 0;
        struct ibv_wc wc[8];
        int mine = 0;
        for (int t = 0; t < 4; t++) {
            int k = cq->context->ops.poll_cq(cq, 8, wc);
            for (int i = 0; i < k; i++) mine += wc[i].wr_id == 7;
        }
        printf("fence=%d reply=%s kept=%d\n", f, strstr(rep, "out of memory") ? "oom" : rep, mine);
        return 0;
    }
    if (!strcmp(c, "tables")) {
        struct u32map m = { 0 };
        fail_calloc = 1;
        int empty = PUT(&m, 1, 2);
        fail_calloc = 0;
        int i, ok = 1;
        for (i = 0; i < 32; i++) ok &= PUT(&m, 100 + i, i) == 0;  /* the first table holds 64 */
        fail_calloc = 1;
        int over = PUT(&m, 999, 7);  /* would grow: the old table takes it */
        uint32_t v = 0;
        int found = map_get(&m, 999, &v) == 0 && v == 7;
        for (i = 0; i < 64 && PUT(&m, 2000 + i, i) == 0; i++) {}
        int full = i;  /* how many more it took before refusing */
        int slot = qslot_add(NULL);
        fail_calloc = 0;
        union ibv_gid g;
        memset(&g, 7, sizeof(g));
        fail_realloc = 1;
        struct rport *rp = rport_get(&g);
        fail_realloc = 0;
        printf("empty=%d fill=%d over=%d found=%d full_after=%d slot=%d rport_null=%d\n", empty, ok, over, found,
               full, slot, rp == NULL);
        return 0;
    }
    printf("unknown case %s\n", c);
    return 2;
}
"""

# The real libraries, preloaded. APP: a CUDA process whose first record
# fails (the library built with REALLOC_FAILS_WHEN_ENV), then waits.
INJECT = r"""
#define _GNU_SOURCE
#include <stdlib.h>
static inline void *inject_realloc(void *p, size_t n)
{
    const char *e = getenv("NVSNAP_TEST_FAIL_REALLOC");
    return e && *e == '1' ? NULL : realloc(p, n);
}
#define realloc inject_realloc
"""

APP = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/syscall.h>
#include <unistd.h>
/* Which thread runs backtrace(), whose first call loads the unwinder
 * (dlopen: the loader lock): never the app's thread that holds the shim's
 * lock while it records an allocation it has no memory for. */
static long main_tid;
static int bt_main, bt_other;
int backtrace(void **b, int n)
{
    static int (*real)(void **, int);
    if (!real) real = (int (*)(void **, int))dlsym(RTLD_NEXT, "backtrace");
    __atomic_add_fetch(syscall(SYS_gettid) == main_tid ? &bt_main : &bt_other, 1, __ATOMIC_SEQ_CST);
    return real ? real(b, n) : 0;
}
int main(void)
{
    main_tid = syscall(SYS_gettid);
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    int (*reg)(void *, size_t, unsigned) = h ? (int (*)(void *, size_t, unsigned))dlsym(h, "cuMemHostRegister_v2") : NULL;
    if (!reg) { printf("no cuMemHostRegister_v2\n"); return 2; }
    static char buf[8192];
    setenv("NVSNAP_TEST_FAIL_REALLOC", "1", 1);
    int r = reg(buf, sizeof(buf), 0);
    unsetenv("NVSNAP_TEST_FAIL_REALLOC");
    for (int i = 0; i < 500 && !__atomic_load_n(&bt_other, __ATOMIC_SEQ_CST); i++) usleep(10000);
    printf("reg=%d bt_main=%d bt_other=%d\nready\n", r, bt_main, __atomic_load_n(&bt_other, __ATOMIC_SEQ_CST));
    fflush(stdout);
    sleep(60);
    return 0;
}
"""

# nvidia-smi as the shim sees it: NVML's driver ioctls (a root client, an
# IMEX channel subscription, another root client) and libcuda through dlsym.
# FAKE_IOCTL, after the shim in LD_PRELOAD, answers the driver's requests.
SMI = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <sys/ioctl.h>
#include <unistd.h>
struct rm_control { uint32_t hClient, hObject, cmd, flags; uint64_t params; uint32_t paramsSize, status; };
struct rm_alloc { uint32_t hRoot, hObjectParent, hObjectNew, hClass; uint64_t pAllocParms, pRights;
                  uint32_t paramsSize, flags, status; };
struct rm_subscribe { uint64_t devDescriptor; uint32_t channel, pad; };
#define NV_IOC(nr, T) ((3UL << 30) | ((unsigned long)sizeof(T) << 16) | ('F' << 8) | (nr))
int main(void)
{
    int fd = open("/dev/null", O_RDWR), ch = open("/dev/null", O_RDONLY);
    struct rm_alloc a = { .hObjectNew = 0xc1d00001, .hClass = 0x41 };
    struct rm_subscribe s = { (uint64_t)ch, 0, 0 };
    struct rm_control c = { a.hObjectNew, a.hObjectNew, 0xd08, 0, (uint64_t)(uintptr_t)&s, sizeof(s), 0 };
    struct rm_alloc b = { .hObjectNew = 0xc1d00002, .hClass = 0x41 };
    int r1 = ioctl(fd, NV_IOC(0x2B, struct rm_alloc), &a);
    int r2 = ioctl(fd, NV_IOC(0x2A, struct rm_control), &c);
    int r3 = ioctl(fd, NV_IOC(0x2B, struct rm_alloc), &b);
    void *h = dlopen("libcuda.so.1", RTLD_NOW);
    int (*init)(unsigned) = h ? (int (*)(unsigned))dlsym(h, "cuInit") : NULL;
    int r4 = init ? init(0) : -1;
    printf("smi ioctls=%d,%d,%d cuInit=%d\n", r1, r2, r3, r4);
    return 0;
}
"""

FAKE_IOCTL = r"""
#define _GNU_SOURCE
#include <stdarg.h>
#include <sys/syscall.h>
#include <unistd.h>
int ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (((req >> 8) & 0xff) == 'F') return 0;  /* the driver: done, status 0 */
    return (int)syscall(SYS_ioctl, fd, req, arg);
}
"""


def cc(*args):
    subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", *args], check=True)


def read_lines(p, n, timeout):
    """Up to n lines of p's stdout, all within one deadline: a child that
    hangs before it writes them costs the deadline, then cleanup kills it."""
    end, buf, lines = time.monotonic() + timeout, b"", []
    fd = p.stdout.fileno()
    while len(lines) < n:
        left = end - time.monotonic()
        if left <= 0 or not select.select([fd], [], [], left)[0]:
            break
        chunk = os.read(fd, 4096)
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf and len(lines) < n:
            line, buf = buf.split(b"\n", 1)
            lines.append(line.decode().strip())
    return lines


class NoAbort(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.ibv = os.path.exists(os.path.join(IBV_INC, "infiniband/verbs.h"))
        cls.tmp = t = tempfile.mkdtemp()
        sources = {"stub.c": STUB, "stubprop.c": STUB_PROP, "gprobe.c": GPROBE, "inject.h": INJECT, "app.c": APP, "smi.c": SMI,
                   "fakeioctl.c": FAKE_IOCTL}
        for name, text in sources.items():
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        subprocess.run(["gcc", "-shared", "-fPIC", "-Wl,-soname,libcuda.so.1", "-I", CUDA_INC, "-o",
                        os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c"), os.path.join(t, "stubprop.c")],
                       check=True)
        cc("-Wno-unused-function", "-I", SRC, "-I", CUDA_INC, "-o", os.path.join(t, "gprobe"),
           os.path.join(t, "gprobe.c"), "-L", t, "-l:libcuda.so.1", "-ldl", "-lpthread")
        # The library as the agent image builds it, and the same with an
        # injectable realloc.
        cc("-fpatchable-function-entry=4", "-fPIC", "-shared", "-I", SRC, "-I", CUDA_INC,
           "-o", os.path.join(t, "libnvsnap_gpushare.so"), os.path.join(SRC, "gpushare.c"), "-ldl", "-lpthread")
        os.mkdir(os.path.join(t, "inject"))
        cc("-fpatchable-function-entry=4", "-fPIC", "-shared", "-include", os.path.join(t, "inject.h"), "-I", SRC,
           "-I", CUDA_INC, "-o", os.path.join(t, "inject", "libnvsnap_gpushare.so"), os.path.join(SRC, "gpushare.c"),
           "-ldl", "-lpthread")
        cc("-rdynamic", "-o", os.path.join(t, "app"), os.path.join(t, "app.c"), "-ldl")
        cc("-o", os.path.join(t, "smi"), os.path.join(t, "smi.c"), "-ldl")
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(t, "libfakeioctl.so"),
                        os.path.join(t, "fakeioctl.c")], check=True)
        if cls.ibv:
            from test_ibv import FAKE, FAKE_MAP  # noqa: E402  (the fake verbs)
            with open(os.path.join(t, "fake.c"), "w") as f:
                f.write(FAKE)
            with open(os.path.join(t, "fake.map"), "w") as f:
                f.write(FAKE_MAP)
            # fakes_raise: the fake's event trigger, looked up where it is.
            iprobe = IPROBE.replace("static char rep[256];", """static void fakes_raise(struct ibv_qp *q)
{
    void (*f)(struct ibv_qp *) = (void (*)(struct ibv_qp *))dlsym(real_lib, "fake_raise_qp_event");
    if (f) f(q);
}
static char rep[256];""", 1)
            with open(os.path.join(t, "iprobe.c"), "w") as f:
                f.write(iprobe)
            subprocess.run(["gcc", "-shared", "-fPIC", "-I", IBV_INC,
                            "-Wl,--version-script=" + os.path.join(t, "fake.map"),
                            "-o", os.path.join(t, "libibverbs.so.1"), os.path.join(t, "fake.c")], check=True)
            cc("-Wno-unused-function", "-I", IBV_INC, "-I", CUDA_INC, "-I", SRC, "-rdynamic",
               "-o", os.path.join(t, "iprobe"), os.path.join(t, "iprobe.c"), "-ldl", "-lpthread")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def run_probe(self, probe, case, *args):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, NVSNAP_IBV_REAL_LIB=os.path.join(self.tmp, "libibverbs.so.1"))
        p = subprocess.run([os.path.join(self.tmp, probe), case, *args], capture_output=True, text=True, timeout=60,
                           env=env)
        # Never killed by the library: no abort, no fault.
        self.assertEqual(p.returncode, 0, "%s %s: exit %d\n%s%s" % (probe, case, p.returncode, p.stdout, p.stderr))
        kv = {}
        for word in p.stdout.split():
            if "=" in word:
                k, v = word.split("=", 1)
                kv[k] = v
        return kv, p.stdout + p.stderr

    # ── libnvsnap_gpushare ──────────────────────────────────────────────

    def test_quiesce_whose_verify_log_cannot_record_refuses(self):
        # Review: the verify log's record failed after the untracked check,
        # and quiesce still answered ok. Since #3996 the verify log records
        # nothing (an id names an allocation, never an address), so no
        # memory cannot lose a record there: nothing is registered, nothing
        # is marked untracked, and quiesce goes on.
        kv, out = self.run_probe("gprobe", "verifyoom")
        self.assertEqual((kv.get("before"), kv.get("untracked"), kv.get("xregs")), ("0", "0", "0"), out)
        self.assertEqual((kv.get("quiesce"), kv.get("closed")), ("ok", "11"), out)

    def test_first_pending_record_lost_in_a_map_or_bind_passes_through(self):
        # Pass 17 (P1): cuMemMap and cuMulticastBindMem segfaulted when the
        # first pending-record allocation failed (a lookup of the record
        # never inserted). Each one alone: the call succeeds and is
        # recorded, and the process is not capturable.
        kv, out = self.run_probe("gprobe", "pendmap")
        self.assertEqual((kv.get("call"), kv.get("untracked"), kv.get("pends"), kv.get("lmaps")), ("0", "1", "0", "1"),
                         out)
        self.assertEqual((kv.get("quiesce"), kv.get("closed")), ("shim_oom", "00"), out)
        kv, out = self.run_probe("gprobe", "pendbind")
        self.assertEqual((kv.get("call"), kv.get("untracked"), kv.get("pends"), kv.get("mcbinds"), kv.get("binds")),
                         ("0", "1", "0", "1", "1"), out)
        self.assertEqual((kv.get("quiesce"), kv.get("closed")), ("shim_oom", "00"), out)

    def test_control_quiesces(self):
        kv, out = self.run_probe("gprobe", "control")
        self.assertEqual(kv.get("reg"), "0", out)
        self.assertIn("quiesce=ok quiesced", out)

    def test_host_register_goes_through_and_quiesce_refuses_for_good(self):
        kv, out = self.run_probe("gprobe", "hostreg")
        self.assertEqual((kv.get("reg"), kv.get("quiesce"), kv.get("closed")), ("0", "shim_oom", "00"), out)
        self.assertEqual((kv.get("reg2"), kv.get("quiesce2"), kv.get("closed2")), ("0", "shim_oom", "00"), out)
        self.assertIn("this process cannot be checkpointed", out)

    def test_release_refuses_after_an_unrecorded_call_since_quiesce(self):
        kv, out = self.run_probe("gprobe", "release")
        self.assertEqual(kv.get("quiesce"), "ok", out)
        self.assertEqual((kv.get("reg"), kv.get("release")), ("0", "shim_oom"), out)
        # Refused before anything was dropped.
        self.assertEqual((kv.get("unregs"), kv.get("virt")), ("0", "0"), out)

    def test_alloc_falls_back_to_the_drivers(self):
        kv, out = self.run_probe("gprobe", "alloc")
        self.assertEqual((kv.get("alloc"), kv.get("driver"), kv.get("driver_allocs")), ("0", "1", "1"), out)
        # Ours undone, nothing recorded.
        self.assertEqual((kv.get("creates"), kv.get("releases"), kv.get("unmaps"), kv.get("vallocs")),
                         ("1", "1", "1", "0"), out)
        # The tool reaches the process, which refuses.
        self.assertEqual((kv.get("ctl"), kv.get("quiesce")), ("0", "shim_oom"), out)
        self.assertEqual((kv.get("free"), kv.get("driver_freed")), ("0", "1"), out)

    def test_a_vmm_free_that_fails_part_way_is_finished_by_the_retry(self):
        for step in ("unmap", "release", "afree"):
            kv, out = self.run_probe("gprobe", "freeretry", step)
            self.assertEqual((kv.get("alloc"), kv.get("free1")), ("0", "2"), out)
            self.assertEqual(kv.get("quiesce_refused"), "1", "quiesce took half a free (%s): %s" % (step, out))
            self.assertEqual(kv.get("free2"), "0", out)
            self.assertEqual(kv.get("legacy"), "0", "the retry went to the legacy cuMemFree (%s): %s" % (step, out))
            self.assertEqual((kv.get("unmaps"), kv.get("releases"), kv.get("afrees")), ("1", "1", "1"),
                             "each step ran once (%s): %s" % (step, out))

    def test_host_alloc_falls_back_to_the_drivers(self):
        kv, out = self.run_probe("gprobe", "hostalloc")
        self.assertEqual((kv.get("hostalloc"), kv.get("driver_host_allocs"), kv.get("unregs"), kv.get("hregs")),
                         ("0", "1", "1", "0"), out)
        self.assertEqual((kv.get("ctl"), kv.get("quiesce")), ("0", "shim_oom"), out)
        self.assertEqual((kv.get("free"), kv.get("driver_freed")), ("0", "1"), out)

    def test_export_without_an_id_is_still_closed_at_release(self):
        kv, out = self.run_probe("gprobe", "export")
        self.assertEqual((kv.get("export"), kv.get("listed"), kv.get("after_release")), ("0", "2", "1"), out)

    def test_release_refused_untouched_keeps_the_hold_lease(self):
        kv, out = self.run_probe("gprobe", "lease")
        self.assertEqual((kv.get("quiesced"), kv.get("refused"), kv.get("closed_while_alive")), ("1", "1", "1"), out)
        # The holder left without a rollback: its lease reopens the gates.
        self.assertEqual(kv.get("closed_after_exit"), "0", out)

    def test_ipc_key_it_cannot_record_fails_out_of_memory(self):
        kv, out = self.run_probe("gprobe", "ipcget")
        # No handle whose key no importer would find.
        self.assertEqual((kv.get("ipcget"), kv.get("xregs")), ("2", "0"), out)

    def test_unbind_of_an_unrecorded_import_reaches_the_live_handle(self):
        kv, out = self.run_probe("gprobe", "unbind")
        self.assertEqual((kv.get("unbind"), kv.get("app_value"), kv.get("live")), ("0", "1", "1"), out)

    def test_multicast_before_release_gets_the_drivers_handle(self):
        kv, out = self.run_probe("gprobe", "mcplain")
        self.assertEqual((kv.get("mc"), kv.get("driver_handle"), kv.get("releases")), ("0", "1", "0"), out)
        self.assertEqual(kv.get("quiesce"), "shim_oom", out)

    def test_after_release_unrecordable_handles_fail_out_of_memory(self):
        for case in ("virt_create", "virt_retain", "virt_import"):
            with self.subTest(case=case):
                kv, out = self.run_probe("gprobe", case)
                # CUDA_ERROR_OUT_OF_MEMORY, and the driver's object released.
                self.assertEqual((kv.get("r"), kv.get("releases")), ("2", "1"), out)

    def test_release_saves_nothing_it_cannot_record(self):
        kv, out = self.run_probe("gprobe", "xdrop")
        self.assertEqual((kv.get("reply"), kv.get("unmapped"), kv.get("released"), kv.get("xdrops")),
                         ("err", "0", "0", "0"), out)

    def test_load_creates_nothing_it_cannot_record(self):
        kv, out = self.run_probe("gprobe", "load")
        self.assertEqual((kv.get("creates"), kv.get("xdrops"), kv.get("reply")), ("0", "1", "oom"), out)

    def test_load_of_an_allocation_a_swap_translates_needs_no_new_swap(self):
        kv, out = self.run_probe("gprobe", "load", "swapped")
        self.assertEqual((kv.get("creates"), kv.get("xdrops"), kv.get("swaps"), kv.get("reply"), kv.get("swap_moved")),
                         ("1", "0", "1", "ok", "1"), out)

    def test_load_reserves_the_fabric_export_before_replacing_the_memory(self):
        kv, out = self.run_probe("gprobe", "fabload")
        self.assertEqual((kv.get("replaced"), kv.get("same_handle"), kv.get("pubs"), kv.get("reply")),
                         ("1", "0", "1", "ok"), out)
        kv, out = self.run_probe("gprobe", "fabload", "oom")
        self.assertEqual((kv.get("replaced"), kv.get("same_handle"), kv.get("pubs"), kv.get("reply")),
                         ("0", "1", "0", "oom"), out)

    def test_load_replaces_memory_whose_swap_moves_with_a_full_swap_table(self):
        # Review: replace_alloc reserved a swap it would not append.
        kv, out = self.run_probe("gprobe", "fabload", "swapfull")
        self.assertEqual((kv.get("replaced"), kv.get("pubs"), kv.get("reply")), ("1", "1", "ok"), out)

    def test_load_skips_a_freed_fabric_export_without_reserving(self):
        # Review: an export whose allocation was unmapped (its id gone) took
        # a publication slot first, so load failed with no room for an
        # export it then skips.
        kv, out = self.run_probe("gprobe", "fabload", "freed")
        self.assertEqual((kv.get("replaced"), kv.get("pubs"), kv.get("reply")), ("0", "0", "ok"), out)

    def test_load_of_an_allocation_the_app_released_needs_no_swap(self):
        kv, out = self.run_probe("gprobe", "load", "rel")
        self.assertEqual((kv.get("creates"), kv.get("xdrops"), kv.get("swaps"), kv.get("reply")), ("1", "0", "0", "ok"), out)

    def test_fabric_map_out_of_memory_fails(self):
        kv, out = self.run_probe("gprobe", "fabmap")
        self.assertEqual((kv.get("entries"), kv.get("reply")), ("0", "oom"), out)

    # ── libnvsnap_ibv ───────────────────────────────────────────────────

    def needs_ibv(self):
        if not self.ibv:
            self.skipTest("needs infiniband/verbs.h (IBV_INC)")

    def test_ibv_control_fences(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "control")
        self.assertEqual((kv.get("up"), kv.get("fence")), ("0", "0"), out)

    def test_ibv_objects_work_unrecorded_and_fence_refuses(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "create")
        # A receive that cannot be recorded is refused whole (ENOMEM, as the
        # provider out of memory), never posted unrecorded (main, #3838).
        self.assertEqual((kv.get("up"), kv.get("post_recv"), kv.get("post_send")), ("0", "12", "0"), out)
        self.assertEqual(kv.get("polled"), "1", out)  # the write completed, as without the library
        self.assertEqual((kv.get("fence"), kv.get("reply"), kv.get("query_after")), ("-1", "shim_oom", "0"), out)

    def test_ibv_event_without_memory_reaches_nccl_as_its_shadow(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "event")
        # A spare record: NCCL gets the shadow, and its ack reaches the real object.
        self.assertEqual((kv.get("get"), kv.get("as_shadow"), kv.get("unacked")), ("0", "1", "0"), out)
        # Nothing was lost: the process stays capturable.
        self.assertEqual((kv.get("destroy"), kv.get("marked")), ("0", "0"), out)

    def test_ibv_event_on_an_unrecorded_queue_pair_is_its_shadow(self):
        # 13th review: the queue pair's record failed (out of memory), and
        # an async event then handed NCCL the provider's queue pair; its
        # ibv_modify_qp crashed the worker.
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "untracked_event")
        self.assertEqual((kv.get("get"), kv.get("qp_shadow")), ("0", "1"), out)
        self.assertEqual((kv.get("modify"), kv.get("destroy")), ("0", "0"), out)

    def test_ibv_events_beyond_the_spare_records_refuse(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "events")
        self.assertEqual((kv.get("get"), kv.get("shadows"), kv.get("last_real")), ("0", "64", "1"), out)
        # Every ack reached the real object.
        self.assertEqual((kv.get("unacked"), kv.get("destroy")), ("0", "0"), out)
        self.assertEqual((kv.get("fence"), kv.get("reply")), ("-1", "shim_oom"), out)

    def test_ibv_suspend_waits_for_an_event_on_a_spare_record(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "spare_suspend")
        self.assertEqual((kv.get("get"), kv.get("spare"), kv.get("fence")), ("0", "1", "0"), out)
        self.assertEqual((kv.get("suspend"), kv.get("reply")), ("-1", "unacked"), out)
        kv, out = self.run_probe("iprobe", "spare_suspend", "ack")
        self.assertEqual((kv.get("spare"), kv.get("suspend"), kv.get("reply")), ("1", "0", "ok"), out)

    def test_ibv_unrecorded_context_still_counts(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "ctx")
        # gpushare fences when the count is above 0 (ibv_devices), and the fence refuses.
        self.assertEqual((kv.get("open"), kv.get("count"), kv.get("fence"), kv.get("reply")),
                         ("1", "1", "-1", "shim_oom"), out)

    def test_ibv_fence_without_room_loses_no_completion(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "held")
        self.assertEqual((kv.get("fence"), kv.get("reply"), kv.get("kept")), ("-1", "oom", "1"), out)

    def test_ibv_tables_fail_without_abort(self):
        self.needs_ibv()
        kv, out = self.run_probe("iprobe", "tables")
        self.assertEqual((kv.get("empty"), kv.get("fill"), kv.get("over"), kv.get("found")), ("-1", "1", "0", "1"), out)
        # The old table keeps one slot free, so a probe always ends.
        self.assertEqual(kv.get("full_after"), str(64 - 33 - 1), out)
        self.assertEqual((kv.get("slot"), kv.get("rport_null")), ("-1", "1"), out)

    # ── preloaded ───────────────────────────────────────────────────────

    def test_preloaded_process_runs_on_and_answers_not_capturable(self):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp,
                   LD_PRELOAD=os.path.join(self.tmp, "inject", "libnvsnap_gpushare.so"))
        p = subprocess.Popen([os.path.join(self.tmp, "app")], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                             text=True, env=env)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.addCleanup(p.stderr.close)
        self.addCleanup(p.stdout.close)
        lines = read_lines(p, 2, 30)
        if p.poll() is not None or lines[-1:] != ["ready"]:
            p.wait(timeout=10)
            self.fail("app: exit %s (%s), out %s, err %s" % (
                p.returncode, signal.Signals(-p.returncode).name if p.returncode and p.returncode < 0 else "",
                lines, p.stderr.read()))
        kv = dict(w.split("=", 1) for w in lines[0].split())
        self.assertEqual(kv["reg"], "0", lines)
        # Review: the first unrecordable call started the control socket,
        # and with it the fault handler's unwinder, under the shim's lock.
        self.assertEqual(kv["bt_main"], "0", "the unwinder was loaded on the app's thread: %s" % lines)
        self.assertNotEqual(kv["bt_other"], "0", "no fault handler was installed: %s" % lines)
        s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        s.settimeout(10)
        s.connect("\0nvsnap-gpushare.%d" % p.pid)
        s.send(b"quiesce\0")
        reply = s.recv(4096).rstrip(b"\0").decode()
        s.close()
        self.assertTrue(reply.startswith("err not capturable: shim_oom"), reply)
        self.assertIsNone(p.poll())  # still running

    def test_readiness_read_has_a_deadline(self):
        # Review: a child that never wrote "ready" blocked the test forever.
        p = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(30)"], stdout=subprocess.PIPE)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.addCleanup(p.stdout.close)
        t0 = time.monotonic()
        self.assertEqual(read_lines(p, 2, 1), [])
        self.assertLess(time.monotonic() - t0, 5)
        q = subprocess.Popen([sys.executable, "-I", "-c", "print('a'); print('ready')"], stdout=subprocess.PIPE)
        self.addCleanup(q.wait)
        self.addCleanup(q.stdout.close)
        self.assertEqual(read_lines(q, 2, 10), ["a", "ready"])

    def preload(self, argv, *extra):
        libs = [os.path.join(self.tmp, "libnvsnap_gpushare.so"), *extra]
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, LD_PRELOAD=" ".join(libs))
        return subprocess.run(argv, capture_output=True, text=True, timeout=60, env=env)

    def test_non_cuda_child_runs_as_without_the_shim(self):
        p = self.preload(["/bin/sh", "-c", "echo hi; ls / >/dev/null; " + sys.executable +
                          " -I -c 'import fcntl, select, termios, sys; p = select.poll(); p.register(0); p.poll(0); "
                          "print(\"py ok\")' </dev/null"])
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.split(), ["hi", "py", "ok"], p.stdout + p.stderr)
        self.assertNotIn("nvsnap-gpushare", p.stderr)

    def test_nvidia_smi_like_child_runs_as_without_the_shim(self):
        p = self.preload([os.path.join(self.tmp, "smi")], os.path.join(self.tmp, "libfakeioctl.so"))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertEqual(p.stdout.strip(), "smi ioctls=0,0,0 cuInit=0", p.stdout + p.stderr)
        self.assertNotIn("nvsnap-gpushare", p.stderr)


if __name__ == "__main__":
    unittest.main()
