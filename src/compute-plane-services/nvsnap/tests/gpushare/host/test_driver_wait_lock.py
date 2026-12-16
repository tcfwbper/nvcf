#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""libnvsnap_gpushare never holds its state lock (mu) across a driver call
that may wait for another thread, process or device.

The bug: w_map held mu across the real cuMemMap. For a multicast object,
cuMemMap waits until every device has joined the object. With NCCL's
symmetric memory (4 GPUs, one process each) rank 0 maps the object while a
late rank still asks rank 0's proxy thread for the object's fd; that thread's
cuMemExportToShareableHandle waited for mu in w_export, so the late rank
never joined and all four ranks hung.

No GPU: a probe program includes gpushare.c and calls its wrappers against a
stub driver whose cuMemMap of a multicast object waits until all of its
devices were added, and whose join, bind and unbind can be made to wait for
an export by another thread. A 10 s watchdog in the probe turns a deadlock
into a failure. The test checks that

  * a multicast map lets another thread export the object and join the last
    device (the hang above), and a join or an unbind that waits for a peer
    lets another thread export;
  * the control thread gets the state lock while a map waits in the driver
    (peers' "whose" lookups are answered);
  * cuMemMap, cuMulticastAddDevice, cuMulticastBind* and cuMulticastUnbind
    wait at the closed memory gate, and a checkpoint ("quiesce") cannot
    close the gate while a map is in the driver;
  * what another thread does to the handle while a map is in the driver is
    kept: a cuMemRelease marks the new mapping released and keeps its
    export, which gets its id; if the map fails, the export is forgotten;
    a released import stays tracked (its fd too), and its fd is closed if
    the map fails; a join during the map of an import is recorded (on the
    multicast object it makes of the import, with the mapping); a failed map
    changes no table;
  * an unbind in the driver keeps a new bind of the same range out until
    it has recorded itself, so it does not drop the new bind's entry; a
    release of memory during its bind is recorded on the bind;
  * "quiesce" waits for a map that needs the state lock to record itself,
    "release" needs both gates closed, a peer's export does not replace an
    allocation under a map or a bind in the driver, an export released during a map
    goes only to that map, and a join of an import being mapped gets the
    driver's handle.
  * an app thread cancelled while its unmap waits for a map of the same
    range goes through and is cancelled after, leaving mu and the range
    records free; a call keeps the caller's cancel state and a pending
    cancel (NOCANCEL).

Run: python3 -I tests/gpushare/host/test_driver_wait_lock.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")

STUB = r"""
#define _GNU_SOURCE
#include <cuda.h>
#include <fcntl.h>
#include <string.h>
#include <unistd.h>
#define LD(x) __atomic_load_n(&(x), __ATOMIC_SEQ_CST)
#define INC(x) __atomic_add_fetch(&(x), 1, __ATOMIC_SEQ_CST)
/* Set by the probe. */
int stub_hold_map;   /* cuMemMap waits while set, unless stub_map_go is its call's number (1, 2, ...) */
int stub_map_go;
CUmemGenericAllocationHandle stub_add_h;  /* the handle the last join got */
int stub_fail_map;   /* cuMemMap fails */
CUmemGenericAllocationHandle stub_reuse_h;  /* cuMemCreate returns this handle value, as the driver reuses one */
int stub_wait_export;  /* 1 join, 2 unbind, 4 bind: wait until an export */
int stub_hold_bind, stub_hold_unbind;  /* bind (unbind) waits while set */
void (*stub_after_map)(void);  /* run by a map that succeeded, before it returns */
/* Read by the probe. */
int stub_in_map, stub_in_add, stub_in_unbind, stub_in_bind;
int stub_maps, stub_adds, stub_unbinds, stub_binds, stub_exports, stub_releases;

#define MC_BASE 0x1000ULL
static unsigned mc_need[16], mc_added[16];
static int n_mc, n_mem, n_imp;

static void until_export(void) { while (!LD(stub_exports)) usleep(1000); }

CUresult cuInit(unsigned f) { (void)f; return 0; }
CUresult cuGetErrorName(CUresult r, const char **s) { (void)r; *s = "stub"; return 0; }
CUresult cuDeviceGetCount(int *n) { *n = 2; return 0; }
CUresult cuDevicePrimaryCtxGetState(CUdevice d, unsigned *f, int *a) { (void)d; *f = 0; *a = 1; return 0; }
CUresult cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) { (void)d; *c = (CUcontext)1; return 0; }
CUresult cuDevicePrimaryCtxRelease(CUdevice d) { (void)d; return 0; }
CUresult cuCtxPushCurrent(CUcontext c) { (void)c; return 0; }
CUresult cuCtxPopCurrent(CUcontext *c) { *c = (CUcontext)1; return 0; }
CUresult cuCtxGetDevice(CUdevice *d) { *d = 0; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuDeviceGetAttribute(int *v, CUdevice_attribute a, CUdevice d) { (void)a; (void)d; *v = 0; return 0; }
CUresult cuPointerGetAttribute(void *v, CUpointer_attribute a, CUdeviceptr p) { (void)a; (void)p; *(int *)v = 0; return 0; }
CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *p, CUmemGenericAllocationHandle h)
{ (void)h; memset(p, 0, sizeof(*p)); p->type = CU_MEM_ALLOCATION_TYPE_PINNED;
  p->location.type = CU_MEM_LOCATION_TYPE_DEVICE; return 0; }
int stub_accesses;  /* cuMemSetAccess calls */
CUresult cuMemSetAccess(CUdeviceptr va, size_t s, const CUmemAccessDesc *d, size_t n)
{ (void)va; (void)s; (void)d; (void)n; __atomic_add_fetch(&stub_accesses, 1, __ATOMIC_SEQ_CST); return 0; }

CUresult cuMulticastCreate(CUmemGenericAllocationHandle *h, const CUmulticastObjectProp *p)
{
    int i = n_mc++;
    mc_need[i] = p->numDevices;
    *h = MC_BASE + i;
    return 0;
}
/* A multicast object is ready once all of its devices were added. */
static int mc_ready(CUmemGenericAllocationHandle h)
{
    return h < MC_BASE || h >= MC_BASE + 16 || LD(mc_added[h - MC_BASE]) >= mc_need[h - MC_BASE];
}
CUresult cuMulticastAddDevice(CUmemGenericAllocationHandle h, CUdevice d)
{
    (void)d;
    stub_add_h = h;
    INC(stub_in_add);
    if (LD(stub_wait_export) & 1) until_export();
    if (h >= MC_BASE && h < MC_BASE + 16) INC(mc_added[h - MC_BASE]);
    INC(stub_adds);
    return 0;
}
static CUresult bind(void)
{
    INC(stub_in_bind);
    if (LD(stub_wait_export) & 4) until_export();
    while (LD(stub_hold_bind)) usleep(1000);
    INC(stub_binds);
    return 0;
}
CUresult cuMulticastBindMem(CUmemGenericAllocationHandle mc, size_t mo, CUmemGenericAllocationHandle m, size_t o,
                            size_t s, unsigned long long f)
{ (void)mc; (void)mo; (void)m; (void)o; (void)s; (void)f; return bind(); }
CUresult cuMulticastBindAddr(CUmemGenericAllocationHandle mc, size_t mo, CUdeviceptr p, size_t s, unsigned long long f)
{ (void)mc; (void)mo; (void)p; (void)s; (void)f; return bind(); }
CUresult cuMulticastUnbind(CUmemGenericAllocationHandle mc, CUdevice d, size_t mo, size_t s)
{
    (void)mc; (void)d; (void)mo; (void)s;
    INC(stub_in_unbind);
    if (LD(stub_wait_export) & 2) until_export();
    while (LD(stub_hold_unbind)) usleep(1000);
    INC(stub_unbinds);
    return 0;
}
/* As the driver: mapping a multicast object waits until it is ready. */
CUresult cuMemMap(CUdeviceptr va, size_t s, size_t o, CUmemGenericAllocationHandle h, unsigned long long f)
{
    (void)va; (void)s; (void)o; (void)f;
    int my = INC(stub_in_map);
    while (!mc_ready(h) || (LD(stub_hold_map) && LD(stub_map_go) != my)) usleep(1000);
    if (LD(stub_fail_map)) return CUDA_ERROR_INVALID_VALUE;
    INC(stub_maps);
    if (stub_after_map) stub_after_map();
    return 0;
}
int stub_unmaps;
CUresult cuMemUnmap(CUdeviceptr va, size_t s) { (void)va; (void)s; INC(stub_unmaps); return 0; }
CUresult cuMemExportToShareableHandle(void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType t,
                                      unsigned long long f)
{
    (void)h; (void)f;
    if (t != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return CUDA_ERROR_NOT_SUPPORTED;
    *(int *)sh = open("/dev/null", O_RDONLY | O_CLOEXEC);
    INC(stub_exports);
    return 0;
}
CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType t)
{ (void)os; (void)t; *h = 0x3000 + n_imp++; return 0; }
CUresult cuMemCreate(CUmemGenericAllocationHandle *h, size_t s, const CUmemAllocationProp *p, unsigned long long f)
{ (void)s; (void)p; (void)f; *h = stub_reuse_h ? stub_reuse_h : 0x2000 + n_mem++; return 0; }
CUresult cuMemRelease(CUmemGenericAllocationHandle h) { (void)h; INC(stub_releases); return 0; }
"""

PROBE = r"""
#define _GNU_SOURCE
#include <pthread.h>
/* accmap: the condition variable the accessor thread (acc_thread) waits
 * on, once it does (acc_cv). */
static __thread int acc_thread;
static pthread_cond_t *volatile acc_cv;
/* cancelvop: how many waits on watch_cv began. */
static pthread_cond_t *volatile watch_cv;
static int watch_in;
static int probe_cond_wait(pthread_cond_t *c, pthread_mutex_t *m)
{
    if (acc_thread) __atomic_store_n(&acc_cv, c, __ATOMIC_SEQ_CST);
    if (c == watch_cv) __atomic_add_fetch(&watch_in, 1, __ATOMIC_SEQ_CST);
    return pthread_cond_wait(c, m);
}
#define pthread_cond_wait probe_cond_wait
#include "gpushare.c"
#undef pthread_cond_wait
#include <signal.h>

extern int stub_hold_map, stub_map_go, stub_fail_map, stub_wait_export, stub_hold_bind, stub_hold_unbind;
extern CUmemGenericAllocationHandle stub_add_h, stub_reuse_h;
extern void (*stub_after_map)(void);
extern int stub_unmaps;
extern int stub_in_map, stub_in_add, stub_in_unbind, stub_in_bind;
extern int stub_maps, stub_adds, stub_unbinds, stub_binds, stub_exports, stub_releases, stub_accesses;
#define LD(x) __atomic_load_n(&(x), __ATOMIC_SEQ_CST)
#define ST(x, v) __atomic_store_n(&(x), v, __ATOMIC_SEQ_CST)
#define SZ (2UL << 20)
#define VA 0x7f0000000000ULL

/* A deadlock fails the probe here, not at the test's timeout. */
static void on_alarm(int s)
{
    static const char m[] = "watchdog=1\n";
    ssize_t __attribute__((unused)) w = write(1, m, sizeof(m) - 1);
    (void)s;
    _exit(3);
}
static void until(int *x, int v) { while (LD(*x) < v) usleep(1000); }
static void wait_waiting(struct gate *g, int n)
{
    for (int i = 0; i < 5000; i++) {
        pthread_mutex_lock(&gate_mu);
        int w = g->waiting;
        pthread_mutex_unlock(&gate_mu);
        if (w >= n) return;
        usleep(1000);
    }
    printf("no_waiter=1\n");
    exit(9);
}

static CUmemGenericAllocationHandle mc_new(unsigned ndev)
{
    CUmulticastObjectProp p = { .numDevices = ndev, .size = SZ,
                                .handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR };
    CUmemGenericAllocationHandle h = 0;
    if (w_mc_create(&h, &p) != CUDA_SUCCESS) { printf("mc_create=failed\n"); exit(4); }
    return h;
}
static CUmemGenericAllocationHandle mem_new(void)
{
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                              .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                              .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } };
    CUmemGenericAllocationHandle h = 0;
    if (w_mem_create(&h, SZ, &p, 0) != CUDA_SUCCESS) { printf("mem_create=failed\n"); exit(4); }
    return h;
}
static CUmemGenericAllocationHandle imp_new(void)
{
    CUmemGenericAllocationHandle h = 0;
    int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
    if (w_import(&h, (void *)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) != CUDA_SUCCESS) {
        printf("import=failed\n");
        exit(4);
    }
    close(fd);
    return h;
}
/* Does the keeper hold reference slot (an import's fd)? settle: wait up
 * to 1 s for it to go (a drop is the keeper's, done without a request). */
static int kheld(int slot, int settle)
{
    for (int i = 0;; i++) {
        int k = 0;
        pthread_mutex_lock(&klmu);
        for (int j = 0; j < n_krefs; j++) k |= krefs[j].slot == slot && krefs[j].kind == 'u';
        pthread_mutex_unlock(&klmu);
        if (!k || !settle || i == 100) return k;
        usleep(10000);
    }
}
static int mc_index(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_mcs; i++) if (mcs[i].app_h == h) return i;
    return -1;
}

static CUmemGenericAllocationHandle th_h;
static CUresult th_r = 99, th_r2 = 99;

/* The late rank's request, served by rank 0's proxy thread, then the late
 * rank's join (here the same process's second device). */
static void *peer_join(void *a)
{
    (void)a;
    until(&stub_in_map, 1);
    int fd = -1;
    th_r = w_export(&fd, th_h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    th_r2 = w_mc_add(th_h, 1);
    return NULL;
}
/* Another thread exports some allocation once in is set. */
static int *export_after;
static void *peer_export(void *a)
{
    (void)a;
    until(export_after, 1);
    int fd = -1;
    th_r = w_export(&fd, mem_new(), CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    return NULL;
}
static CUresult th_ra = 99;
static void *accessor(void *a)
{
    (void)a;
    acc_thread = 1;
    CUmemAccessDesc d = { { CU_MEM_LOCATION_TYPE_DEVICE, 0 }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    th_ra = w_set_access(VA, SZ, &d, 1);
    return NULL;
}
static void *mapper(void *a)
{
    (void)a;
    th_r = w_map(VA, SZ, 0, th_h, 0);
    return NULL;
}
/* An app thread unmaps VA while a map of it is between the driver and its
 * record: the driver's map is done, and the unmap of it runs (up to 2 s)
 * before the map returns from the driver. */
static int unmap_done;
static void *unmapper(void *a) { (void)a; w_unmap(VA, SZ); ST(unmap_done, 1); return NULL; }
static void unmap_during_map(void)
{
    pthread_t u;
    stub_after_map = NULL;
    pthread_create(&u, NULL, unmapper, NULL);
    pthread_detach(u);
    for (int i = 0; i < 2000 && !LD(unmap_done); i++) usleep(1000);
}
/* A second map of th_h, at another address. */
static CUresult th_r3 = 99;
static void *mapper2(void *a)
{
    (void)a;
    th_r3 = w_map(VA + 8 * SZ, SZ, 0, th_h, 0);
    return NULL;
}
static CUmemGenericAllocationHandle th_mem;
static CUresult th_rb = 99;
static void *binder_mem(void *a) { (void)a; th_rb = w_mc_bind_mem(th_h, 0, th_mem, 0, SZ, 0); return NULL; }
static void *binder_addr(void *a) { (void)a; th_rb = w_mc_bind_addr(th_h, 0, VA, SZ, 0); return NULL; }
static void *unbinder(void *a) { (void)a; th_r = w_mc_unbind(th_h, 0, 0, SZ); return NULL; }
static char q_rep[256];
static void *quiescer(void *a) { (void)a; do_quiesce(q_rep, sizeof(q_rep)); return NULL; }

/* cancelvop, cancelstate: an app thread's unmap; then whether it returned
 * (cv_returned), its cancel state after the call (cv_state), and whether
 * it ran past a cancellation point after it (cv_after). */
static int cv_returned, cv_state = -1, cv_after;
static void *cancel_unmapper(void *a)
{
    if (a == (void *)1) pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, NULL);
    if (a == (void *)2) pthread_cancel(pthread_self());  /* pending when the call starts */
    w_unmap(VA, SZ);
    ST(cv_returned, 1);
    int st = -1;
    pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, &st);  /* not a cancellation point */
    ST(cv_state, st);
    if (a == (void *)1) pthread_setcancelstate(st, NULL);
    pthread_testcancel();
    ST(cv_after, 1);
    return NULL;
}

/* Gated calls. */
static void *g_map(void *a) { (void)a; th_r = w_map(VA, SZ, 0, th_h, 0); return NULL; }
static void *g_add(void *a) { (void)a; th_r = w_mc_add(th_h, 0); return NULL; }
static void *g_bind(void *a) { (void)a; th_r = w_mc_bind_addr(th_h, 0, VA, SZ, 0); return NULL; }
static void *g_unbind(void *a) { (void)a; th_r = w_mc_unbind(th_h, 0, 0, SZ); return NULL; }

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    signal(SIGALRM, on_alarm);
    alarm(10);
    const char *c = argc > 1 ? argv[1] : "";
    pthread_t t;
    if (!strcmp(c, "mcmap")) {
        /* NCCL symmetric memory: the object has 2 devices, this rank added
         * its own and maps; the other's export and join come while the map
         * waits in the driver. */
        th_h = mc_new(2);
        if (w_mc_add(th_h, 0) != CUDA_SUCCESS) return 5;
        pthread_create(&t, NULL, peer_join, NULL);
        CUresult r = w_map(VA, SZ, 0, th_h, 0);
        pthread_join(t, NULL);
        int m = mc_index(th_h);
        printf("map=%d export=%d join=%d mcmaps=%d ndev=%d\n", r, th_r, th_r2, n_mcmaps, m < 0 ? -1 : mcs[m].ndev);
        return 0;
    }
    if (!strcmp(c, "mcadd") || !strcmp(c, "mcunbind")) {
        /* The join (unbind) waits for a peer that needs an export here. */
        int add = !strcmp(c, "mcadd");
        th_h = mc_new(1);
        if (!add && (w_mc_add(th_h, 0) || w_mc_bind_addr(th_h, 0, VA, SZ, 0))) return 5;
        ST(stub_wait_export, add ? 1 : 2);
        export_after = add ? &stub_in_add : &stub_in_unbind;
        pthread_create(&t, NULL, peer_export, NULL);
        CUresult r = add ? w_mc_add(th_h, 0) : w_mc_unbind(th_h, 0, 0, SZ);
        pthread_join(t, NULL);
        int m = mc_index(th_h);
        printf("call=%d export=%d ndev=%d binds=%d\n", r, th_r, m < 0 ? -1 : mcs[m].ndev, n_mcbinds);
        return 0;
    }
    if (!strcmp(c, "ctlfree")) {
        /* The control thread's lock (lock_ctl, 2 s) while a map waits. */
        th_h = mem_new();
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        int e = lock_ctl();
        if (!e) pthread_mutex_unlock(&mu);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        printf("lock_ctl=%d map=%d lmaps=%d\n", e, th_r, n_lmaps);
        return 0;
    }
    if (!strcmp(c, "gates")) {
        /* Each call waits at the closed memory gate, and runs once it opens. */
        CUmemGenericAllocationHandle mem = mem_new(), mc = mc_new(1);
        struct { const char *name; void *(*fn)(void *); CUmemGenericAllocationHandle h; int *count; } g[] = {
            { "map", g_map, mem, &stub_maps }, { "join", g_add, mc, &stub_adds },
            { "bind", g_bind, mc, &stub_binds }, { "unbind", g_unbind, mc, &stub_unbinds },
        };
        for (size_t i = 0; i < sizeof(g) / sizeof(g[0]); i++) {
            int before = LD(*g[i].count);
            th_h = g[i].h;
            mgate.closed = 1;
            pthread_create(&t, NULL, g[i].fn, NULL);
            /* Ungated, the call returns at once: give it the time to. */
            for (int k = 0; k < 200 && LD(*g[i].count) == before && !LD(mgate.waiting); k++) usleep(1000);
            int ran_closed = LD(*g[i].count) - before;
            if (!ran_closed) wait_waiting(&mgate, 1);
            gate_open();
            pthread_join(t, NULL);
            printf("%s_closed=%d %s_open=%d\n", g[i].name, ran_closed, g[i].name, LD(*g[i].count) - before);
        }
        return 0;
    }
    if (!strcmp(c, "inflight")) {
        /* quiesce's gate_close while a map waits in the driver. */
        th_h = mem_new();
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        int closed = gate_close(&mgate, 100);
        ST(stub_hold_map, 0);
        gate_open();
        pthread_join(t, NULL);
        printf("gate_close=%d map=%d\n", closed, th_r);
        return 0;
    }
    if (!strcmp(c, "relmap") || !strcmp(c, "relmapfail")) {
        /* NCCL exports a buffer before it maps it; the app releases the
         * handle while the map is in the driver. */
        int fail = !strcmp(c, "relmapfail");
        th_h = mem_new();
        int fd = -1;
        if (w_export(&fd, th_h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 5;
        ST(stub_hold_map, 1);
        ST(stub_fail_map, fail);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        CUresult rr = w_release(th_h);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        printf("map=%d release=%d lmaps=%d app_rel=%d exps=%d id=%d\n", th_r, rr, n_lmaps,
               n_lmaps ? lmaps[0].app_rel : -1, n_exps, n_exps ? exps[0].id != 0 : -1);
        return 0;
    }
    if (!strcmp(c, "relagenfail")) {
        /* As relagen, B exported too, and A's map fails before B's map
         * returns: A's failure drops only A's export; B's gets its id. */
        th_h = mem_new();
        int fd = -1;
        if (w_export(&fd, th_h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 5;
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        CUresult ra = w_release(th_h);
        ST(stub_reuse_h, th_h);
        CUmemGenericAllocationHandle b = mem_new();
        int fd2 = -1;
        if (w_export(&fd2, b, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 5;
        pthread_t t2;
        pthread_create(&t2, NULL, mapper2, NULL);
        until(&stub_in_map, 2);
        CUresult rb = w_release(b);
        ST(stub_fail_map, 1);
        ST(stub_map_go, 1);
        pthread_join(t, NULL);
        int left = n_exps;
        ST(stub_fail_map, 0);
        ST(stub_map_go, 2);
        pthread_join(t2, NULL);
        printf("same_h=%d release_a=%d release_b=%d map_a=%d map_b=%d left_after_a=%d exps=%d b_id=%d\n", b == th_h, ra,
               rb, th_r != 0, th_r3, left, n_exps, n_exps ? exps[0].id != 0 : -1);
        return 0;
    }
    if (!strcmp(c, "relagen")) {
        /* A is exported, then released while its map is in the driver. The
         * driver hands A's handle value to a new allocation B, which is
         * mapped and released while that map is in the driver too. B's map
         * succeeds, then A's fails: A's export is B's no more than before. */
        th_h = mem_new();
        int fd = -1;
        if (w_export(&fd, th_h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 5;
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        CUresult ra = w_release(th_h);
        ST(stub_reuse_h, th_h);
        CUmemGenericAllocationHandle b = mem_new();
        pthread_t t2;
        pthread_create(&t2, NULL, mapper2, NULL);
        until(&stub_in_map, 2);
        CUresult rb = w_release(b);
        ST(stub_map_go, 2);
        pthread_join(t2, NULL);
        int b_id = n_exps ? exps[0].id != 0 : -1;
        ST(stub_fail_map, 1);
        ST(stub_map_go, 1);
        pthread_join(t, NULL);
        printf("same_h=%d release_a=%d release_b=%d map_b=%d map_a=%d a_got_b_id=%d lmaps=%d exps=%d\n",
               b == th_h, ra, rb, th_r3, th_r != 0, b_id, n_lmaps, n_exps);
        return 0;
    }
    if (!strcmp(c, "accmap")) {
        /* The app sets access on a range while a map of it is in the
         * driver: the access must reach the mapping's record (a restore
         * sets only the recorded access). */
        th_h = imp_new();
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        /* The map stays in the driver until the accessor waits for it
         * (on vop_cv) or reaches the driver first (early: the order is
         * lost); 5 s at most. */
        pthread_t s;
        pthread_create(&s, NULL, accessor, NULL);
        int waited = 0, early = 0;
        for (int i = 0; i < 5000 && !waited && !early; i++) {
            waited = __atomic_load_n(&acc_cv, __ATOMIC_SEQ_CST) == &vop_cv;
            early = LD(stub_accesses) > 0;
            if (!waited && !early) usleep(1000);
        }
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        pthread_join(s, NULL);
        printf("waited=%d early=%d map=%d access=%d maps=%d nacc=%d\n", waited, early, th_r, th_ra, n_maps,
               n_maps ? (int)maps[0].nacc : -1);
        return 0;
    }
    if (!strcmp(c, "imptrim")) {
        /* While an import's map is in the driver: the app releases it and
         * unmaps something else (which trims released imports). */
        th_h = imp_new();
        int slot = imps[0].uc.kept ? imps[0].uc.slot : -1;
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        CUresult ra = 0;
        CUresult rr = w_release(th_h);
        CUresult ru = w_unmap(VA + 64 * SZ, SZ);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        printf("map=%d add=%d release=%d unmap=%d imps=%d mcs=%d maps=%d imp_ok=%d ufd_kept=%d\n", th_r, ra, rr, ru,
               n_imps, n_mcs, n_maps,
               n_maps == 1 && maps[0].imp < n_imps && imps[maps[0].imp].app_h == th_h,
               n_imps ? imps[0].uc.kept && imps[0].uc.slot == slot && kheld(slot, 0) : 0);
        return 0;
    }
    if (!strcmp(c, "quiescemap")) {
        /* quiesce starts while a map is in the driver; the map returns
         * once quiesce waits for the memory gate to drain, and then needs
         * mu to record itself. */
        th_h = mem_new();
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        pthread_t q;
        pthread_create(&q, NULL, quiescer, NULL);
        until(&mgate.closed, 1);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        pthread_join(q, NULL);
        printf("quiesce=%s map=%d lmaps=%d\n", !strcmp(q_rep, "ok quiesced") ? "ok" : "busy", th_r, n_lmaps);
        gate_open();
        return 0;
    }
    if (!strcmp(c, "replace")) {
        /* A peer's export replaces an allocation (replace_alloc) while a
         * second map of it is in the driver. */
        th_h = mem_new();
        if (w_map(VA, SZ, 0, th_h, 0) != CUDA_SUCCESS) return 5;
        int before = LD(stub_in_map);
        ST(stub_hold_map, 1);
        ST(stub_map_go, before);
        pthread_create(&t, NULL, mapper2, NULL);
        until(&stub_in_map, before + 1);
        pthread_mutex_lock(&mu);
        CUresult rr = replace_alloc(0);
        pthread_mutex_unlock(&mu);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        printf("replace=%d map=%d\n", rr, th_r3);
        return 0;
    }
    if (!strcmp(c, "holdrelease")) {
        /* After "hold" only the launch gate is closed. */
        lgate.closed = 1;
        char rep[256];
        do_release(rep, sizeof(rep), NULL);
        printf("release=%s\n", !strcmp(rep, "err not quiesced") ? "refused" : "ran");
        return 0;
    }
    if (!strcmp(c, "relreuse") || !strcmp(c, "relreusefail")) {
        /* Map 1 is in the driver when the app releases the handle; map 2
         * starts after the release, of another allocation that got the same
         * handle value. relreuse: map 2 returns first (it must not take the
         * released export); relreusefail: map 1 fails first, then map 2 (the
         * export must not outlive the last map that saw the release). */
        int fail = !strcmp(c, "relreusefail");
        th_h = mem_new();
        int fd = -1;
        if (w_export(&fd, th_h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 5;
        ST(stub_hold_map, 1);
        ST(stub_fail_map, fail);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        CUresult rr = w_release(th_h);
        pthread_t t2;
        pthread_create(&t2, NULL, mapper2, NULL);
        until(&stub_in_map, 2);
        pthread_t first = fail ? t : t2, second = fail ? t2 : t;
        ST(stub_map_go, fail ? 1 : 2);
        pthread_join(first, NULL);
        ST(stub_hold_map, 0);
        pthread_join(second, NULL);
        unsigned long long id1 = 0;
        for (int i = 0; i < n_xregs; i++) if (xregs[i].va == VA) id1 = xregs[i].id;
        printf("release=%d map1=%d map2=%d exps=%d id_of_map1=%d\n", rr, th_r, th_r3, n_exps,
               n_exps == 1 && id1 && exps[0].id == id1);
        return 0;
    }
    if (!strcmp(c, "translate")) {
        /* After a checkpoint the app holds values of ours (virt). A join of
         * an import whose map is in the driver goes to the driver with the
         * driver's handle. */
        virt = 1;
        th_h = imp_new();
        CUmemGenericAllocationHandle drv = imps[0].cur_h;
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        w_mc_add(th_h, 0);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        printf("app_differs=%d driver_handle=%d\n", th_h != drv, stub_add_h == drv);
        return 0;
    }
    if (!strcmp(c, "mapunmap")) {
        /* 13th review: both driver calls succeeded, the unmap's record
         * first; the map then recorded the address unmapped already, and
         * "release" unmapped it again. */
        th_h = mem_new();
        stub_after_map = unmap_during_map;
        pthread_create(&t, NULL, mapper, NULL);
        pthread_join(t, NULL);
        for (int i = 0; i < 5000 && !LD(unmap_done); i++) usleep(1000);
        pthread_mutex_lock(&mu);
        int left = 0;
        for (int i = 0; i < n_lmaps; i++) left += lmaps[i].va == VA;
        pthread_mutex_unlock(&mu);
        printf("map=%d unmapped=%d unmaps=%d recorded=%d\n", th_r, LD(unmap_done), LD(stub_unmaps), left);
        return 0;
    }
    if (!strcmp(c, "cancelvop")) {
        /* Review of #4189 (pass 22): an app thread's unmap waits for a map
         * of the same range that is in the driver (vop_begin) and is
         * cancelled there. Cancelled in the wait, it would leave with mu
         * held: every later call, and the map's own record, would hang. */
        th_h = mem_new();
        ST(stub_hold_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        watch_cv = &vop_cv;
        pthread_t u;
        pthread_create(&u, NULL, cancel_unmapper, NULL);
        until(&watch_in, 1);
        usleep(50000);
        pthread_cancel(u);
        usleep(200000);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        void *rv = NULL;
        pthread_join(u, &rv);
        int mu_free = pthread_mutex_trylock(&mu) == 0;
        int vops_left = n_vops, left = 0;
        for (int i = 0; i < n_lmaps; i++) left += lmaps[i].va == VA;
        if (mu_free) pthread_mutex_unlock(&mu);
        printf("in=%d map=%d unmaps=%d returned=%d cancelled=%d after=%d mu_free=%d vops=%d recorded=%d\n",
               LD(watch_in), th_r, LD(stub_unmaps), LD(cv_returned), rv == PTHREAD_CANCELED, LD(cv_after), mu_free,
               vops_left, left);
        return 0;
    }
    if (!strcmp(c, "cancelstate")) {
        /* Review of #4189 (pass 22): a call leaves the app thread's cancel
         * state as it found it, and a cancel pending at the call acts at
         * the thread's next cancellation point after it. */
        const char *nm[] = { "enabled", "disabled", "pending" };
        for (long k = 0; k < 3; k++) {
            ST(cv_returned, 0), ST(cv_state, -1), ST(cv_after, 0);
            void *rv = NULL;
            pthread_create(&t, NULL, cancel_unmapper, (void *)k);
            pthread_join(t, &rv);
            printf("%s=%d,%s,%d,%d ", nm[k], LD(cv_returned),
                   LD(cv_state) == PTHREAD_CANCEL_ENABLE ? "enable" : LD(cv_state) == PTHREAD_CANCEL_DISABLE ? "disable" : "?",
                   rv == PTHREAD_CANCELED, LD(cv_after));
        }
        printf("\n");
        return 0;
    }
    if (!strcmp(c, "mapfail")) {
        /* A failed map of an import, a multicast object and a local
         * allocation changes no table. */
        CUmemGenericAllocationHandle hs[3] = { imp_new(), mc_new(1), mem_new() };
        if (w_mc_add(hs[1], 0) != CUDA_SUCCESS) return 5;  /* ready: its map does not wait */
        ST(stub_fail_map, 1);
        int bad = 0;
        for (int i = 0; i < 3; i++) bad += w_map(VA, SZ, 0, hs[i], 0) == CUDA_SUCCESS;
        printf("succeeded=%d maps=%d mcmaps=%d lmaps=%d imps=%d released=%d pends=%d inflight=%d\n", bad, n_maps,
               n_mcmaps, n_lmaps, n_imps, imps[0].app_released, n_pends, LD(mgate.inflight));
        return 0;
    }
    if (!strcmp(c, "joinmap") || !strcmp(c, "joinmapfail")) {
        /* The app joins an import (a multicast object whose creator was
         * not found) while its map is in the driver. joinmapfail: the map
         * fails. The join is recorded either way. */
        int fail = !strcmp(c, "joinmapfail");
        th_h = imp_new();
        ST(stub_hold_map, 1);
        ST(stub_fail_map, fail);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        CUresult ra = w_mc_add(th_h, 0);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        int m = mc_index(th_h);
        printf("map=%d add=%d mcs=%d ndev=%d mcmaps=%d maps=%d untracked=%d\n", th_r, ra, n_mcs,
               m < 0 ? -1 : mcs[m].ndev, n_mcmaps, n_maps, n_untracked);
        return 0;
    }
    if (!strcmp(c, "impfailfd")) {
        /* The app releases an import while its map is in the driver; the
         * map fails. Nothing uses the import then: its fd is closed. */
        th_h = imp_new();
        int slot = imps[0].uc.kept ? imps[0].uc.slot : -1;
        ST(stub_hold_map, 1);
        ST(stub_fail_map, 1);
        pthread_create(&t, NULL, mapper, NULL);
        until(&stub_in_map, 1);
        CUresult rr = w_release(th_h);
        int kept = slot >= 0 && kheld(slot, 0);
        ST(stub_hold_map, 0);
        pthread_join(t, NULL);
        printf("map=%d release=%d kept_during=%d closed_after=%d ufd=%d\n", th_r, rr, kept,
               slot >= 0 && !kheld(slot, 1), n_imps ? imps[0].uc.kept : 0);
        return 0;
    }
    if (!strcmp(c, "unbindbind")) {
        /* An unbind is in the driver when another thread binds the same
         * device and range again. The bind waits for the unbind's record
         * (bindop_begin), so the unbind does not drop the new bind's entry.
         * The unbind returns only once the bind waits there; without that
         * wait the bind never gets there, and the watchdog fails the probe. */
        th_h = mc_new(1);
        if (w_mc_add(th_h, 0) || w_mc_bind_addr(th_h, 0, VA, SZ, 0)) return 5;
        ST(stub_hold_unbind, 1);
        pthread_create(&t, NULL, unbinder, NULL);
        until(&stub_in_unbind, 1);
        int before = LD(stub_binds);
        pthread_t b;
        pthread_create(&b, NULL, binder_addr, NULL);
        until(&bindop_waits, 1);
        int overlapped = LD(stub_binds) > before;
        ST(stub_hold_unbind, 0);
        pthread_join(t, NULL);
        pthread_join(b, NULL);
        printf("unbind=%d bind=%d overlapped=%d binds=%d\n", th_r, th_rb, overlapped, n_mcbinds);
        return 0;
    }
    if (!strcmp(c, "relbind")) {
        /* The app releases memory while its cuMulticastBindMem is in the
         * driver: the bind's record says so, as for a release after it. */
        th_mem = mem_new();
        th_h = mc_new(1);
        if (w_mc_add(th_h, 0)) return 5;
        ST(stub_hold_bind, 1);
        pthread_create(&t, NULL, binder_mem, NULL);
        until(&stub_in_bind, 1);
        CUresult rr = w_release(th_mem);
        ST(stub_hold_bind, 0);
        pthread_join(t, NULL);
        printf("release=%d bind=%d binds=%d memh_released=%d\n", rr, th_rb, n_mcbinds,
               n_mcbinds ? mcbinds[0].memh_released : -1);
        return 0;
    }
    if (!strcmp(c, "replacebind")) {
        /* A peer's export replaces an allocation (replace_alloc) while a
         * cuMulticastBindMem of it is in the driver. */
        th_mem = mem_new();
        if (w_map(VA, SZ, 0, th_mem, 0) != CUDA_SUCCESS) return 5;
        th_h = mc_new(1);
        if (w_mc_add(th_h, 0)) return 5;
        ST(stub_hold_bind, 1);
        pthread_create(&t, NULL, binder_mem, NULL);
        until(&stub_in_bind, 1);
        pthread_mutex_lock(&mu);
        CUresult rr = replace_alloc(0);
        pthread_mutex_unlock(&mu);
        ST(stub_hold_bind, 0);
        pthread_join(t, NULL);
        printf("replace=%d bind=%d binds=%d\n", rr, th_rb, n_mcbinds);
        return 0;
    }
    return 2;
}
"""


class DriverWaitLock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = tempfile.mkdtemp()
        for name, text in (("stub.c", STUB), ("probe.c", PROBE)):
            with open(os.path.join(cls.tmp, name), "w") as f:
                f.write(text)
        subprocess.run(["gcc", "-shared", "-fPIC", "-I", CUDA_INC, "-o", os.path.join(cls.tmp, "libcuda.so.1"),
                        os.path.join(cls.tmp, "stub.c")], check=True)
        subprocess.run(["gcc", "-O2", "-I", SRC, "-I", CUDA_INC, "-o", os.path.join(cls.tmp, "probe"),
                        os.path.join(cls.tmp, "probe.c"), os.path.join(cls.tmp, "libcuda.so.1"),
                        "-Wl,-rpath," + cls.tmp, "-ldl", "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, case):
        p = subprocess.run([os.path.join(self.tmp, "probe"), case], capture_output=True, text=True, timeout=30)
        out = dict(kv.split("=", 1) for line in p.stdout.split("\n") for kv in line.split() if "=" in kv)
        self.assertNotIn("watchdog", out, "%s: deadlock (watchdog after 10 s): %s" % (case, p.stdout + p.stderr))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return out

    def test_unmap_during_a_map_never_leaves_the_address_recorded(self):
        # 13th review (P2): the driver mapped, an app thread's unmap of the
        # same range succeeded and recorded itself, and only then did the
        # map record the address: an entry for memory no longer mapped,
        # which "release" unmapped again.
        out = self.probe("mapunmap")
        self.assertEqual((out["map"], out["unmapped"], out["unmaps"]), ("0", "1", "1"), out)
        self.assertEqual(out["recorded"], "0", "a mapping unmapped while its map was being recorded stayed recorded: %s" % out)

    def test_cancelled_unmap_waiting_for_a_map_of_its_range_leaves_nothing_held(self):
        # Review of #4189 (pass 22): an unmap that waits for a map of the
        # same range (vop_begin) is cancelled there. It goes through once
        # the map is recorded and is cancelled after; mu and the range
        # records are free, the mapping is gone.
        out = self.probe("cancelvop")
        self.assertEqual(out["in"], "1", "the unmap never waited for the map: %s" % out)
        self.assertEqual((out["mu_free"], out["vops"]), ("1", "0"), "left held: %s" % out)
        self.assertEqual((out["map"], out["unmaps"], out["recorded"]), ("0", "1", "0"), out)
        self.assertEqual((out["returned"], out["cancelled"], out["after"]), ("1", "1", "0"), out)

    def test_a_call_keeps_the_callers_cancel_state_and_a_pending_cancel(self):
        # Review of #4189 (pass 22): every entry point disables cancellation
        # for the call only. The caller's state after the call is the one
        # it had (enabled, disabled); a cancel pending at the call acts at
        # the caller's next cancellation point after it (cancelled, and
        # nothing past it ran); a disabled thread is not cancelled.
        out = self.probe("cancelstate")
        self.assertEqual(out["enabled"], "1,enable,0,1", out)
        self.assertEqual(out["disabled"], "1,disable,0,1", out)
        self.assertEqual(out["pending"], "1,enable,1,0", out)

    def test_multicast_map_does_not_block_the_export_its_peer_waits_for(self):
        out = self.probe("mcmap")
        self.assertEqual((out["map"], out["export"], out["join"]), ("0", "0", "0"), out)
        self.assertEqual((out["mcmaps"], out["ndev"]), ("1", "2"), "the map or the join was not recorded: %s" % out)

    def test_join_that_waits_for_a_peer_does_not_block_exports(self):
        out = self.probe("mcadd")
        self.assertEqual((out["call"], out["export"]), ("0", "0"), out)
        self.assertEqual(out["ndev"], "1", "the joined device was not recorded: %s" % out)

    def test_unbind_that_waits_for_a_peer_does_not_block_exports(self):
        out = self.probe("mcunbind")
        self.assertEqual((out["call"], out["export"]), ("0", "0"), out)
        self.assertEqual(out["binds"], "0", "the unbound memory is still recorded as bound: %s" % out)

    def test_control_thread_gets_the_state_lock_while_a_map_waits(self):
        out = self.probe("ctlfree")
        self.assertEqual(out["lock_ctl"], "0", "the control thread could not take the state lock during a map")
        self.assertEqual((out["map"], out["lmaps"]), ("0", "1"), out)

    def test_memory_calls_wait_at_the_closed_memory_gate(self):
        out = self.probe("gates")
        for name in ("map", "join", "bind", "unbind"):
            self.assertEqual(out[name + "_closed"], "0", "%s passed the closed memory gate: %s" % (name, out))
            self.assertEqual(out[name + "_open"], "1", "%s did not run once the gate opened: %s" % (name, out))

    def test_checkpoint_cannot_close_the_gate_while_a_map_is_in_the_driver(self):
        out = self.probe("inflight")
        self.assertEqual(out["gate_close"], "-1", "quiesce closed the memory gate over a map in the driver")
        self.assertEqual(out["map"], "0", out)

    def test_release_during_a_map_marks_the_mapping_released_and_keeps_its_export(self):
        out = self.probe("relmap")
        self.assertEqual((out["map"], out["release"], out["lmaps"]), ("0", "0", "1"), out)
        self.assertEqual(out["app_rel"], "1", "a release during the map was lost: %s" % out)
        self.assertEqual((out["exps"], out["id"]), ("1", "1"), "the export of the mapped buffer got no id: %s" % out)

    def test_release_during_a_failed_map_forgets_the_export(self):
        out = self.probe("relmapfail")
        self.assertNotEqual(out["map"], "0", out)
        self.assertEqual((out["lmaps"], out["exps"]), ("0", "0"),
                         "a released, never mapped export was kept after the map failed: %s" % out)

    def test_a_reused_handle_value_does_not_give_its_export_id_to_the_old_allocation(self):
        out = self.probe("relagen")
        self.assertEqual((out["same_h"], out["release_a"], out["release_b"], out["map_b"], out["map_a"]),
                         ("1", "0", "0", "0", "1"), out)
        self.assertEqual(out["a_got_b_id"], "0", "the old allocation's export took the new one's id: %s" % out)
        self.assertEqual((out["lmaps"], out["exps"]), ("1", "0"),
                         "the old allocation's export outlived its failed map: %s" % out)

    def test_access_set_during_a_map_reaches_the_mapping(self):
        out = self.probe("accmap")
        # CodeRabbit (pass 21, N6): the accessor waited for the map, and
        # did not reach the driver while the map was in it.
        self.assertEqual((out["waited"], out["early"]), ("1", "0"), "the access did not wait for the map: %s" % out)
        self.assertEqual((out["map"], out["access"], out["maps"]), ("0", "0", "1"), out)
        self.assertEqual(out["nacc"], "1", "the access set while the map was in the driver was lost: %s" % out)

    def test_a_failed_map_drops_only_its_own_allocations_export(self):
        out = self.probe("relagenfail")
        self.assertEqual((out["same_h"], out["release_a"], out["release_b"], out["map_a"], out["map_b"]),
                         ("1", "0", "0", "1", "0"), out)
        self.assertEqual(out["left_after_a"], "1", "the old allocation's failed map dropped the new one's export: %s" % out)
        self.assertEqual((out["exps"], out["b_id"]), ("1", "1"), out)

    def test_import_released_during_a_map_stays_tracked(self):
        out = self.probe("imptrim")
        self.assertEqual((out["map"], out["add"], out["release"], out["unmap"]), ("0", "0", "0", "0"), out)
        self.assertEqual((out["maps"], out["imp_ok"]), ("1", "1"), "the mapping lost its import: %s" % out)
        self.assertEqual(out["ufd_kept"], "1", "the keeper's fd that finds the exporter was dropped: %s" % out)

    def test_quiesce_waits_for_a_map_that_needs_the_state_lock(self):
        out = self.probe("quiescemap")
        self.assertEqual(out["quiesce"], "ok", "quiesce failed busy behind a map waiting for the state lock: %s" % out)
        self.assertEqual((out["map"], out["lmaps"]), ("0", "1"), out)

    def test_allocation_is_not_replaced_under_a_map_in_the_driver(self):
        out = self.probe("replace")
        self.assertEqual(out["replace"], "801", "replace_alloc ran while a map of the allocation was in the driver: %s"
                         % out)  # CUDA_ERROR_NOT_SUPPORTED
        self.assertEqual(out["map"], "0", out)

    def test_release_refused_with_only_the_launch_gate_closed(self):
        out = self.probe("holdrelease")
        self.assertEqual(out["release"], "refused", "release ran with the memory gate open")

    def test_export_released_during_a_map_goes_to_that_map_only(self):
        out = self.probe("relreuse")
        self.assertEqual((out["release"], out["map1"], out["map2"]), ("0", "0", "0"), out)
        self.assertEqual((out["exps"], out["id_of_map1"]), ("1", "1"),
                         "the released allocation's export got the id of a later map of the same value: %s" % out)

    def test_export_released_during_failed_maps_is_forgotten(self):
        out = self.probe("relreusefail")
        self.assertEqual(out["exps"], "0", "a released, never mapped export was kept: %s" % out)

    def test_join_of_an_import_being_mapped_gets_the_driver_handle(self):
        out = self.probe("translate")
        self.assertEqual(out["app_differs"], "1", out)
        self.assertEqual(out["driver_handle"], "1", "the join got the app's value, not the driver's handle: %s" % out)

    def test_failed_map_changes_no_table(self):
        out = self.probe("mapfail")
        self.assertEqual(out["succeeded"], "0", out)
        self.assertEqual((out["maps"], out["mcmaps"], out["lmaps"], out["imps"], out["released"]),
                         ("0", "0", "0", "1", "0"), out)
        self.assertEqual((out["pends"], out["inflight"]), ("0", "0"),
                         "a failed map left its pending record or its place in the memory gate: %s" % out)

    def test_join_during_a_map_of_the_import_is_recorded(self):
        out = self.probe("joinmap")
        self.assertEqual((out["map"], out["add"]), ("0", "0"), out)
        self.assertEqual((out["mcs"], out["ndev"]), ("1", "1"), "the join was not recorded: %s" % out)
        self.assertEqual((out["mcmaps"], out["maps"], out["untracked"]), ("1", "0", "0"),
                         "the mapping was not recorded on the multicast object: %s" % out)

    def test_join_during_a_failed_map_of_the_import_is_recorded(self):
        out = self.probe("joinmapfail")
        self.assertNotEqual(out["map"], "0", out)
        self.assertEqual(out["add"], "0", out)
        self.assertEqual((out["mcs"], out["ndev"]), ("1", "1"), "the join was not recorded: %s" % out)
        self.assertEqual((out["mcmaps"], out["maps"], out["untracked"]), ("0", "0", "0"), out)

    def test_failed_map_drops_the_keepers_fd_of_an_import_released_meanwhile(self):
        out = self.probe("impfailfd")
        self.assertNotEqual(out["map"], "0", out)
        self.assertEqual((out["release"], out["kept_during"]), ("0", "1"),
                         "the release dropped the keeper's fd of an import being mapped: %s" % out)
        self.assertEqual((out["closed_after"], out["ufd"]), ("1", "0"),
                         "the keeper's fd of a released, never mapped import stayed: %s" % out)

    def test_unbind_does_not_drop_a_bind_made_after_it(self):
        out = self.probe("unbindbind")
        self.assertEqual((out["unbind"], out["bind"]), ("0", "0"), out)
        self.assertEqual(out["overlapped"], "0", "a bind of the object ran while its unbind was in the driver: %s"
                         % out)
        self.assertEqual(out["binds"], "1", "the bind made after the unbind is not recorded: %s" % out)

    def test_release_during_a_bind_marks_the_bind_released(self):
        out = self.probe("relbind")
        self.assertEqual((out["release"], out["bind"], out["binds"]), ("0", "0", "1"), out)
        self.assertEqual(out["memh_released"], "1", "a release during the bind was lost: %s" % out)

    def test_allocation_is_not_replaced_under_a_bind_in_the_driver(self):
        out = self.probe("replacebind")
        self.assertEqual(out["replace"], "801", "replace_alloc ran while a bind of the allocation was in the driver: "
                         "%s" % out)  # CUDA_ERROR_NOT_SUPPORTED
        self.assertEqual((out["bind"], out["binds"]), ("0", "1"), out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
