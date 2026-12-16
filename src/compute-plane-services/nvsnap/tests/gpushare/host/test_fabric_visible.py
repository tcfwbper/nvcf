#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""libnvsnap_gpushare never hides fabric handle support from the workload;
what it cannot checkpoint is refused instead, with the reason.

No GPU: a probe program includes gpushare.c and calls its wrappers and
"quiesce" directly, against a stub driver that reports fabric handle
support, hands out allocations backed by host memory and counts the calls
that would change them. The test checks that

  * the workload reads CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED as
    the driver reports it, with or without NVSNAP_GPUSHARE_FABRIC, and a
    fabric-capable cuMemCreate or cuMulticastCreate reaches the driver;
  * a process that creates fabric-capable memory or a fabric multicast
    object on its own node quiesces as before, with or without
    NVSNAP_GPUSHARE_FABRIC (one pod's fabric use is restored by "load");
  * without NVSNAP_GPUSHARE_FABRIC=1, "quiesce" refuses a fabric import whose
    exporter is not on this node (another node's memory, which only the
    fabric session re-imports), with a reply that names that cause and is
    not "busy" (the tool does not retry it); the gates open again and the
    process's memory is neither unmapped, released nor changed. On the
    fabric path the same import quiesces;
  * "quiesce" refuses memory exported as a fabric handle that "load" could
    not export again: an allocation mapped at more than one address, which
    replace_alloc does not replace (NOT_SUPPORTED), or host memory no GPU
    maps, which "release" does not save either, or device memory no GPU
    has access to, which "release" cannot copy. The reply names that cause
    and is not "busy"; the gates open again and the memory is neither
    unmapped, released nor changed. "release" checks again before it
    changes anything: an alias the app maps after "quiesce" is refused
    there, and the rollback's "load" exports the memory as it is. With two
    exports on a GPU with no free memory, the rollback after a "release"
    that dropped nothing allocates nothing, and after a "release" that saved
    one and then failed it re-creates only that one. Memory exported as a
    fabric handle and mapped once quiesces;
  * an export's id is never moved: when the app unmaps or moves the
    exporter's mapping, "quiesce" refuses and changes nothing, before and
    after the app maps it again, until the app releases the allocation;
    an allocation the app retained and has not released refuses; a retain
    and its paired release cancel and restore coherently, also when the
    driver hands the same handle values out again after a checkpoint;
    the exporter's last reference released under its own import refuses,
    an import whose peer exporter answers "live <id>" with anything but
    ok refuses; when the peer exporter frees its last reference after
    both quiesced, remap either gives the import back readable or fails,
    never "ok" with the mapping empty; and an unmap or import after "quiesce" is refused at
    "release" with a rollback that loads;
  * a process with no fabric use quiesces as before.

Run: python3 -I tests/gpushare/host/test_fabric_visible.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import re
import shutil
import subprocess
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")

STUB = r"""
#include <fcntl.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <cuda.h>
/* Each allocation is host memory; the probe reads it back. */
#define NH 16
unsigned char *stub_mem[NH + 1];
CUmemAllocationProp stub_prop[NH + 1];
CUdeviceptr stub_va[NH + 1];
CUdeviceptr stub_va2[NH + 1];  /* a second address (the app moved its mapping) */
int stub_creates, stub_unmaps, stub_releases, stub_retains, stub_mc_creates;
/* STUB_REUSE: a handle whose references (create, retains) are all
 * released is freed, and the next cuMemCreate hands its value out again,
 * as the driver may. */
static int stub_refs[NH + 1], stub_free[NH], stub_nfree;
unsigned stub_last_types;
/* The newest allocation mapped at va (0: none). */
static int stub_at(CUdeviceptr va)
{
    for (int i = NH; i >= 1; i--)
        if ((stub_va[i] && stub_va[i] == va) || (stub_va2[i] && stub_va2[i] == va)) return i;
    return 0;
}
CUresult cuInit(unsigned f) { (void)f; return 0; }
CUresult cuGetErrorName(CUresult r, const char **s) { (void)r; *s = "stub"; return 0; }
/* STUB_NDEV GPUs (default 1). */
CUresult cuDeviceGetCount(int *n) { *n = getenv("STUB_NDEV") ? atoi(getenv("STUB_NDEV")) : 1; return 0; }
CUresult cuDevicePrimaryCtxGetState(CUdevice d, unsigned *f, int *a) { (void)d; *f = 0; *a = 1; return 0; }
CUresult cuDevicePrimaryCtxRetain(CUcontext *c, CUdevice d) { (void)d; *c = (CUcontext)1; return 0; }
CUresult cuDevicePrimaryCtxRelease(CUdevice d) { (void)d; return 0; }
CUresult cuCtxPushCurrent(CUcontext c) { (void)c; return 0; }
CUresult cuCtxPopCurrent(CUcontext *c) { *c = (CUcontext)1; return 0; }
CUresult cuCtxSynchronize(void) { return 0; }
CUresult cuDeviceGetAttribute(int *v, CUdevice_attribute a, CUdevice d)
{
    (void)d;
    *v = a == CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED;
    return 0;
}
/* The one entry point the attribute probe looks up. */
#undef cuGetProcAddress
CUresult cuGetProcAddress(const char *s, void **p, int v, cuuint64_t f)
{
    (void)v; (void)f;
    *p = strcmp(s, "cuDeviceGetAttribute") ? NULL : (void *)cuDeviceGetAttribute;
    return *p ? CUDA_SUCCESS : CUDA_ERROR_NOT_FOUND;
}
CUresult cuMemCreate(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *p,
                     unsigned long long f)
{
    (void)f;
    /* STUB_MAX_CREATES: the GPU's memory holds that many allocations. */
    const char *cap = getenv("STUB_MAX_CREATES");
    if (stub_creates >= NH || (cap && stub_creates >= atoi(cap))) return CUDA_ERROR_OUT_OF_MEMORY;
    stub_last_types = p->requestedHandleTypes;
    int k = stub_nfree ? stub_free[--stub_nfree] : stub_creates + 1;
    stub_creates++;
    stub_mem[k] = calloc(1, size);
    stub_prop[k] = *p;
    stub_refs[k] = 1;
    stub_va[k] = stub_va2[k] = 0;
    *h = (CUmemGenericAllocationHandle)k;
    return 0;
}
CUresult cuMulticastCreate(CUmemGenericAllocationHandle *h, const CUmulticastObjectProp *p)
{
    stub_last_types = p->handleTypes;
    *h = (CUmemGenericAllocationHandle)(100 + ++stub_mc_creates);
    return 0;
}
/* A fabric handle names the allocation it was exported from (its bytes:
 * 0x40 + handle): importing it gives 200 + that handle, and a mapping of
 * the import reads that allocation (stub_imp_read). Other imports: 200. */
CUresult cuMemImportFromShareableHandle(CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType t)
{
    int k = t == CU_MEM_HANDLE_TYPE_FABRIC ? ((unsigned char *)os)[0] - 0x40 : 0;
    *h = 200 + (k >= 1 && k <= NH ? k : 0);
    return 0;
}
/* Mappings of imports, newest last; an unmap drops those at its address. */
static CUdeviceptr stub_imp_va[64];
static int stub_imp_k[64], stub_nimp;
/* The first byte the import mapped at va reads, -1 when none is mapped. */
int stub_imp_read(CUdeviceptr va)
{
    for (int i = stub_nimp - 1; i >= 0; i--)
        if (stub_imp_va[i] == va) return stub_imp_k[i] ? stub_mem[stub_imp_k[i]][0] : -1;
    return -1;
}
CUresult cuMemExportToShareableHandle(void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType t,
                                      unsigned long long f)
{
    (void)f;
    /* An fd export: a real fd (the peer receives it over the socket). */
    if (t == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) return (*(int *)sh = open("/dev/null", O_RDONLY | O_CLOEXEC)) < 0;
    memset(sh, 0x40 + (int)h, sizeof(CUmemFabricHandle));
    return 0;
}
CUresult cuMemGetAllocationPropertiesFromHandle(CUmemAllocationProp *p, CUmemGenericAllocationHandle h)
{
    if (h < 1 || h > NH) return CUDA_ERROR_INVALID_VALUE;
    *p = stub_prop[h];
    return 0;
}
/* stub_retain_block: the next retain waits inside the driver while
 * stub_in_retain is 1 (the probe clears it); later ones pass. */
int stub_retain_block, stub_in_retain;
CUresult cuMemRetainAllocationHandle(CUmemGenericAllocationHandle *h, void *va)
{
    if (__atomic_exchange_n(&stub_retain_block, 0, __ATOMIC_SEQ_CST)) {
        __atomic_store_n(&stub_in_retain, 1, __ATOMIC_SEQ_CST);
        while (__atomic_load_n(&stub_in_retain, __ATOMIC_SEQ_CST)) usleep(1000);
    }
    int i = stub_at((CUdeviceptr)va);
    for (int j = stub_nimp - 1; !i && j >= 0; j--)  /* an import: its own handle (see the import stub) */
        if (stub_imp_va[j] == (CUdeviceptr)va && stub_imp_k[j]) { *h = 200 + stub_imp_k[j]; return 0; }
    if (!i) return CUDA_ERROR_INVALID_VALUE;
    *h = i;
    stub_retains++;
    stub_refs[i]++;
    return 0;
}
/* GPUs have read-write access to every mapping, unless STUB_NOACCESS is
 * set, or STUB_ACCESS_ONLY names the one GPU that has; host locations
 * never do. */
CUresult cuMemGetAccess(unsigned long long *f, const CUmemLocation *l, CUdeviceptr va)
{
    (void)va;
    const char *only = getenv("STUB_ACCESS_ONLY");
    *f = l->type == CU_MEM_LOCATION_TYPE_DEVICE && !getenv("STUB_NOACCESS") && (!only || atoi(only) == l->id)
         ? CU_MEM_ACCESS_FLAGS_PROT_READWRITE : CU_MEM_ACCESS_FLAGS_PROT_NONE;
    return 0;
}
/* Every mapping: stub_h_at(va, s) is the handle mapped at exactly
 * [va, va + s) (0: none), for mappings made one granule at a time; an
 * unmap must name a mapping's exact range, as the driver requires. */
static CUdeviceptr stub_mlog_va[1024], stub_mlog_was[1024];  /* was: unmapped since */
static size_t stub_mlog_s[1024];
static CUmemGenericAllocationHandle stub_mlog_h[1024];
static int stub_nmlog;
CUmemGenericAllocationHandle stub_h_at(CUdeviceptr va, size_t s)
{
    for (int i = stub_nmlog - 1; i >= 0; i--)
        if (stub_mlog_va[i] == va && stub_mlog_s[i] == s) return stub_mlog_h[i];
    return 0;
}
/* cuMemSetAccess calls, newest last: stub_rw_at(va, s) is 1 when GPU 0
 * was given read-write access to exactly [va, va + s) since it was
 * mapped there. */
static CUdeviceptr stub_alog_va[1024];
static size_t stub_alog_s[1024];
static int stub_alog_rw[1024], stub_nalog;
int stub_rw_at(CUdeviceptr va, size_t s)
{
    for (int i = stub_nalog - 1; i >= 0; i--)
        if (stub_alog_va[i] == va && stub_alog_s[i] == s) return stub_alog_rw[i];
    return 0;
}
/* The first byte read through [va, va + s): -1 when nothing is mapped
 * there or GPU 0 has no access. */
int stub_read(CUdeviceptr va, size_t s)
{
    CUmemGenericAllocationHandle h = stub_h_at(va, s);
    return h >= 1 && h <= NH && stub_rw_at(va, s) ? stub_mem[h][0] : -1;
}
/* STUB_GRAN: the allocation granularity (default 2 MiB). */
CUresult cuMemGetAllocationGranularity(size_t *g, const CUmemAllocationProp *p, CUmemAllocationGranularity_flags o)
{
    (void)p; (void)o;
    *g = getenv("STUB_GRAN") ? strtoull(getenv("STUB_GRAN"), NULL, 0) : (2u << 20);
    return 0;
}
/* STUB_MAP_FAIL_VA, STUB_MAP_FAIL_NTH: the nth map at that address
 * (hex) fails. */
static int stub_maps_there;
CUresult cuMemMap(CUdeviceptr va, size_t s, size_t o, CUmemGenericAllocationHandle h, unsigned long long f)
{
    (void)s; (void)o; (void)f;
    const char *fv = getenv("STUB_MAP_FAIL_VA"), *fn = getenv("STUB_MAP_FAIL_NTH");
    if (fv && fn && strtoull(fv, NULL, 16) == va && ++stub_maps_there == atoi(fn)) return CUDA_ERROR_OUT_OF_MEMORY;
    if (stub_nmlog < 1024) stub_mlog_va[stub_nmlog] = va, stub_mlog_s[stub_nmlog] = s, stub_mlog_h[stub_nmlog++] = h;
    if (h >= 200 && h <= 200 + NH && stub_nimp < 64) stub_imp_va[stub_nimp] = va, stub_imp_k[stub_nimp++] = h - 200;
    if (h >= 1 && h <= NH && !stub_va[h]) stub_va[h] = va;
    else if (h >= 1 && h <= NH && stub_va[h] != va && !stub_va2[h]) stub_va2[h] = va;
    return 0;
}
/* STUB_UNMAP_FAIL_ONCE: the first unmap at that address (hex) fails. */
static int stub_unmap_failed;
CUresult cuMemUnmap(CUdeviceptr va, size_t s)
{
    const char *bad = getenv("STUB_UNMAP_FAIL_ONCE");
    if (bad && !stub_unmap_failed && strtoull(bad, NULL, 16) == va) {
        stub_unmap_failed = 1;
        return CUDA_ERROR_INVALID_VALUE;
    }
    /* STUB_UNMAP_FAIL_VA, STUB_UNMAP_FAIL_NTH: the nth unmap at that
     * address (hex) fails too. */
    static int unmaps_there;
    const char *uv = getenv("STUB_UNMAP_FAIL_VA"), *un = getenv("STUB_UNMAP_FAIL_NTH");
    if (uv && un && strtoull(uv, NULL, 16) == va && ++unmaps_there == atoi(un)) return CUDA_ERROR_INVALID_VALUE;
    int live = 0, was = 0;
    for (int i = 0; i < stub_nmlog; i++) {  /* a logged mapping there: only its exact range */
        if (stub_mlog_va[i] == va && stub_mlog_s[i] != s) return CUDA_ERROR_INVALID_VALUE;
        live |= stub_mlog_va[i] == va;
        was |= stub_mlog_was[i] == va;
    }
    if (was && !live) return CUDA_ERROR_INVALID_VALUE;  /* already unmapped, as the driver refuses */
    for (int i = 0; i < stub_nimp; i++)
        if (stub_imp_va[i] == va) stub_imp_va[i] = 0;
    for (int i = 0; i < stub_nmlog; i++)
        if (stub_mlog_va[i] == va) stub_mlog_was[i] = va, stub_mlog_va[i] = 0;
    for (int i = 0; i < stub_nalog; i++)
        if (stub_alog_va[i] == va) stub_alog_va[i] = 0;
    for (int i = 1; i <= NH; i++) {
        if (stub_va[i] == va) stub_va[i] = 0;
        if (stub_va2[i] == va) stub_va2[i] = 0;
    }
    stub_unmaps++;
    return 0;
}
CUresult cuMemRelease(CUmemGenericAllocationHandle h)
{
    stub_releases++;
    if (getenv("STUB_REUSE") && h >= 1 && h <= NH && --stub_refs[h] == 0) stub_free[stub_nfree++] = (int)h;
    return 0;
}
/* STUB_SETACC_FAIL_VA, STUB_SETACC_FAIL_NTH: the nth access change at
 * that address (hex) fails. */
CUresult cuMemSetAccess(CUdeviceptr va, size_t s, const CUmemAccessDesc *d, size_t n)
{
    static int setacc_there;
    const char *av = getenv("STUB_SETACC_FAIL_VA"), *an = getenv("STUB_SETACC_FAIL_NTH");
    if (av && an && strtoull(av, NULL, 16) == va && ++setacc_there == atoi(an)) return CUDA_ERROR_INVALID_VALUE;
    int rw = 0;
    for (size_t i = 0; i < n; i++)
        rw |= d[i].location.type == CU_MEM_LOCATION_TYPE_DEVICE && d[i].location.id == 0 &&
              d[i].flags == CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
    if (stub_nalog < 1024) stub_alog_va[stub_nalog] = va, stub_alog_s[stub_nalog] = s, stub_alog_rw[stub_nalog++] = rw;
    return 0;
}
CUresult cuMemAddressReserve(CUdeviceptr *va, size_t s, size_t a, CUdeviceptr f, unsigned long long g)
{
    (void)s; (void)a; (void)f; (void)g;
    *va = 0x70000000;
    return 0;
}
/* The driver's own close: no range this stub opens is one (the shim's
 * CUDA IPC opens are cuMem mappings), so it refuses. */
CUresult cuIpcCloseMemHandle(CUdeviceptr va) { (void)va; return CUDA_ERROR_INVALID_VALUE; }
/* STUB_AFREE_FAIL_ONCE: the first address free at that address (hex)
 * fails. stub_afrees: the address frees that succeeded there. */
static int stub_afree_failed;
int stub_afrees;
CUresult cuMemAddressFree(CUdeviceptr va, size_t s)
{
    const char *bad = getenv("STUB_AFREE_FAIL_ONCE");
    /* STUB_AFREE_STRICT: as the driver, refuse to free a reservation
     * that still has a mapping in it. */
    for (int i = 0; getenv("STUB_AFREE_STRICT") && i < stub_nmlog; i++)
        if (stub_mlog_va[i] && stub_mlog_va[i] >= va && stub_mlog_va[i] < va + s) return CUDA_ERROR_INVALID_VALUE;
    if (bad && strtoull(bad, NULL, 16) == va) {
        if (!stub_afree_failed) {
            stub_afree_failed = 1;
            return CUDA_ERROR_INVALID_VALUE;
        }
        stub_afrees++;
    }
    return 0;
}
/* STUB_DTOH_FAIL: the copy out of the allocation mapped at that address
 * (hex) fails, as a GPU fault would. */
CUresult cuMemcpyDtoH_v2(void *dst, CUdeviceptr va, size_t n)
{
    const char *bad = getenv("STUB_DTOH_FAIL");
    int i = stub_at(va);
    if (!i || (bad && strtoull(bad, NULL, 16) == va)) return CUDA_ERROR_LAUNCH_FAILED;
    memcpy(dst, stub_mem[i], n);
    return 0;
}
CUresult cuMemcpyHtoD_v2(CUdeviceptr va, const void *src, size_t n)
{
    int i = stub_at(va);
    if (!i) return CUDA_ERROR_INVALID_VALUE;
    memcpy(stub_mem[i], src, n);
    return 0;
}
CUresult cuMemcpyDtoD_v2(CUdeviceptr d, CUdeviceptr s, size_t n)
{
    int a = stub_at(d), b = stub_at(s);
    if (!a || !b) return CUDA_ERROR_INVALID_VALUE;
    memcpy(stub_mem[a], stub_mem[b], n);
    return 0;
}
"""

PROBE = r"""
#define _GNU_SOURCE
#include <stdlib.h>
/* The importer records' allocations: probe_oom of them fail next. */
static int probe_oom;
static void *probe_realloc(void *p, size_t n) { return probe_oom > 0 && probe_oom-- ? NULL : realloc(p, n); }
#define XREALLOC probe_realloc
#include <stdio.h>
#include <errno.h>
#include <string.h>
/* /proc/PID/stat of probe_proc_fail cannot be read (EACCES) the next
 * probe_proc_fail_n times: a transient /proc failure. */
static int probe_proc_fail, probe_proc_fail_n;
static FILE *probe_fopen(const char *p, const char *m)
{
    char want[40];
    if (probe_proc_fail > 0 && probe_proc_fail_n > 0) {
        snprintf(want, sizeof(want), "/proc/%d/stat", probe_proc_fail);
        if (!strcmp(p, want)) { probe_proc_fail_n--; errno = EACCES; return NULL; }
    }
    return fopen(p, m);
}
#define fopen probe_fopen
/* IPC_OOM_AT (ipc_dead): while one step runs, an allocation of exactly
 * fv_fail_size bytes fails (the stale range's granule map: 4 granules). */
static size_t fv_fail_size;
static void *fv_malloc(size_t n) { return fv_fail_size && n == fv_fail_size ? NULL : malloc(n); }
static void *fv_calloc(size_t a, size_t b) { return fv_fail_size && a * b == fv_fail_size ? NULL : calloc(a, b); }
#define malloc fv_malloc
#define calloc fv_calloc
#include "gpushare.c"
#undef malloc
#undef calloc
static void fv_oom(const char *step, int on)
{
    const char *at = getenv("IPC_OOM_AT");
    if (at && !strcmp(at, step)) fv_fail_size = on ? 4 : 0;
}
#include <sys/wait.h>

extern unsigned char *stub_mem[];
int stub_imp_read(CUdeviceptr va);
CUmemGenericAllocationHandle stub_h_at(CUdeviceptr va, size_t s);
int stub_read(CUdeviceptr va, size_t s);
extern int stub_creates, stub_unmaps, stub_releases, stub_retains, stub_afrees;
extern unsigned stub_last_types;

#define SZ (2u << 20)

/* A change the app makes after "quiesce", on a thread of its own: a
 * memory gate (when the shim has one) holds it until the gates open, so
 * it may never reach the driver before "release". late_done: 1 once it
 * returned, 0 once it waits in the memory gate; neither within 10 s fails
 * the probe (a slow thread is never taken for a gate). */
static const char *late_what;
static CUmemGenericAllocationHandle late_h;
static int late_done, late_r;
static void *late_run(void *a)
{
    (void)a;
    CUmemFabricHandle fh;
    CUmemGenericAllocationHandle ih;
    int r;
    if (!strcmp(late_what, "map")) r = w_map(0x20000000, SZ, 0, late_h, 0);
    else if (!strcmp(late_what, "unmap")) r = w_unmap(0x10000000, SZ);
    else memset(&fh, 0x7e, sizeof(fh)), r = w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
    late_r = r;
    __atomic_store_n(&late_done, 1, __ATOMIC_SEQ_CST);
    return NULL;
}
static void late(const char *what, CUmemGenericAllocationHandle h)
{
    pthread_t t;
    late_what = what, late_h = h;
    if (pthread_create(&t, NULL, late_run, NULL)) exit(3);
    pthread_detach(t);
    int done = 0, held = 0;
    for (int i = 0; i < 10000 && !done && !held; i++) {
        usleep(1000);
        done = __atomic_load_n(&late_done, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&gate_mu);
        held = mgate.waiting > 0;
        pthread_mutex_unlock(&gate_mu);
    }
    if (!done && !held) { printf("late_stuck=1\n"); exit(3); }
    if (done && late_r != CUDA_SUCCESS) exit(3);
    printf("late_done=%d\n", done);
}

static CUdeviceptr free_va;
static int free_done;
static int free_r = -1;
static void *freer(void *a) { (void)a; free_r = w_free(free_va); __atomic_store_n(&free_done, 1, __ATOMIC_SEQ_CST); return NULL; }
static void quiesce(void)
{
    char rep[512];
    do_quiesce(rep, sizeof(rep));
    printf("quiesce=%s\n", rep[0] ? rep : "ok");
    printf("gates_closed=%d\n", lgate.closed | mgate.closed);
}

/* An allocation of the given handle types, mapped and filled. */
static CUmemGenericAllocationHandle alloc_at(CUmemAllocationHandleType types, CUdeviceptr va, CUmemLocationType loc)
{
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED, .requestedHandleTypes = types,
                              .location = { .type = loc, .id = 0 } };
    CUmemGenericAllocationHandle h = 0;
    CUresult r = w_mem_create(&h, SZ, &p, 0);
    printf("create=%d types=%#x\n", (int)r, stub_last_types);
    if (r != CUDA_SUCCESS) exit(0);
    if (w_map(va, SZ, 0, h, 0) != CUDA_SUCCESS) exit(3);
    memset(stub_mem[stub_creates], 0x5a, SZ);
    return h;
}

static CUmemGenericAllocationHandle alloc(CUmemAllocationHandleType types, CUdeviceptr va)
{
    return alloc_at(types, va, CU_MEM_LOCATION_TYPE_DEVICE);
}

static void untouched(int k)
{
    size_t same = 0;
    for (size_t i = 0; i < SZ; i++) same += stub_mem[k][i] == 0x5a;
    /* A reference retained and released again changes nothing. */
    printf("untouched=%d unmaps=%d releases=%d creates=%d\n", same == SZ, stub_unmaps, stub_releases - stub_retains,
           stub_creates);
}

static CUresult ipc_close_r = (CUresult)-1;
static void *ipc_closer(void *arg) { ipc_close_r = w_ipc_close(0x50000000); return arg; }

static char quiesce_rep[512];
static int quiesce_answered;
static void *quiesce_thread(void *arg)
{
    do_quiesce(quiesce_rep, sizeof(quiesce_rep));
    if (!quiesce_rep[0]) strcpy(quiesce_rep, "ok");
    __atomic_store_n(&quiesce_answered, 1, __ATOMIC_SEQ_CST);
    return arg;
}
static void *retain_thread(void *arg)
{
    CUmemGenericAllocationHandle t = 0;
    (void)w_retain(&t, (void *)0x10000000);
    return arg;
}

/* Leaves stale bytes, no NUL, where serve's reply buffer will be. */
static void __attribute__((noinline)) dirty_stack(void)
{
    volatile char b[2 * GPUSHARE_REPLY_MAX];
    for (size_t i = 0; i < sizeof(b); i++) b[i] = 'Q';
}

static int expect_reply(const char *cmd, const char *prefix)
{
    char rep[512] = "";
    if (!request(getpid(), cmd, -1, rep, sizeof(rep), NULL) && !strncmp(rep, prefix, strlen(prefix))) return 0;
    fprintf(stderr, "%s: expected %s, got %s\n", cmd, prefix, rep);
    return -1;
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    if (!strcmp(c, "retry_save") || !strcmp(c, "retry_busy")) {
        /* The first rollback publishes F0 -> F1. On the next attempt
         * this rank drops nothing, but a peer did release its import of
         * F1 and needs a list keyed by F1. Keep a POSIX export too. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000), ih = 0;
        CUmemFabricHandle remote;
        if (w_export(&remote, h, CU_MEM_HANDLE_TYPE_FABRIC, 0)) return 3;
        CUmemFabricHandle initial = remote;
        char cmd[512], rep[512];
        int fd = -1, busy = !strcmp(c, "retry_busy");
        for (int retry = 0; retry < 2; retry++) {
            if (retry && w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 3;
            if (expect_reply("quiesce", "ok") || expect_reply("void 0", "ok not released")) return 3;
            if (retry && !busy) setenv("STUB_DTOH_FAIL", "10000000", 1);
            if (retry && busy) pthread_mutex_lock(&mu);
            int bad = expect_reply("release", !retry ? "ok" : busy ? "err busy (state lock)" : "err release: save app");
            if (retry && busy) pthread_mutex_unlock(&mu);
            if (bad) return 3;
            /* This thread stands in for the driver's restore thread.
             * The first cycle has no POSIX exports to void. */
            snprintf(cmd, sizeof(cmd), "void %d rollback", getpid());
            if (expect_reply(cmd, retry ? "ok not released" : "ok 0 fd")) return 3;
            /* Retrying load within a cycle must keep the original key. */
            if (expect_reply("load", "ok") || expect_reply("load", "ok")) return 3;
            snprintf(cmd, sizeof(cmd), "fabmap %s", getenv("STUB_MAP_PATH"));
            if (expect_reply(cmd, "ok 1 fabric")) return 3;
            snprintf(cmd, sizeof(cmd), "remap %s", getenv("STUB_MAP_PATH"));
            if (expect_reply(cmd, "ok") || expect_reply("resume", "ok")) return 3;
            pthread_mutex_lock(&mu);
            CUresult r = remote_fetch(&remote, &ih, rep, sizeof(rep));
            pthread_mutex_unlock(&mu);
            printf("import%d=%d\n", retry, r == CUDA_SUCCESS && ih == 202);
        }
        printf("changed=%d creates=%d\n", memcmp(&initial, &remote, sizeof(remote)) != 0, stub_creates);
        if (request(getpid(), "whose", fd, rep, sizeof(rep), NULL)) return 3;
        printf("posix=%d\n", !strncmp(rep, "ok ", 3));
        return 0;
    }
    if (!strcmp(c, "livelog")) {
        /* "live" answers on the socket; serve's log line must not print
         * a reply buffer it never wrote (stale stack bytes). */
        int sv[2];
        if (socketpair(AF_UNIX, SOCK_SEQPACKET, 0, sv)) exit(3);
        msg_send(sv[1], "live 1", -1);
        dirty_stack();
        serve(sv[0]);
        return 0;
    }
    if (!strcmp(c, "attr")) {
        int v = -1;
        /* As the app calls it: through whatever the library exports. */
        CUresult r = cuDeviceGetAttribute(&v, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, 0);
        printf("attr=%d r=%d\n", v, (int)r);
        /* Looked up: by dlsym, and through cuGetProcAddress (the hook table). */
        CUresult (*f)(int *, CUdevice_attribute, CUdevice) = dlsym(RTLD_DEFAULT, "cuDeviceGetAttribute");
        void *g = NULL;
        int d = -1, e = -1, hooked = 0;
        if (f) f(&d, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, 0);
        if (w_gpa1("cuDeviceGetAttribute", &g, 12000, 0) == CUDA_SUCCESS && g)
            ((CUresult (*)(int *, CUdevice_attribute, CUdevice))g)(&e, CU_DEVICE_ATTRIBUTE_HANDLE_TYPE_FABRIC_SUPPORTED, 0);
        for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); i++)
            hooked |= hooks[i].name && !strcmp(hooks[i].name, "cuDeviceGetAttribute");
        printf("dlsym=%d gpa=%d hooked=%d\n", d, e, hooked);
        return 0;
    }
    if (!strcmp(c, "fabric") || !strcmp(c, "plain")) {
        int fab = !strcmp(c, "fabric");
        alloc(fab ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        quiesce();
        untouched(1);
        return 0;
    }
    if (!strcmp(c, "mc")) {
        CUmulticastObjectProp p = { .numDevices = 1, .size = SZ, .handleTypes = CU_MEM_HANDLE_TYPE_FABRIC };
        CUmemGenericAllocationHandle h = 0;
        CUresult r = w_mc_create(&h, &p);
        printf("create=%d types=%#x\n", (int)r, stub_last_types);
        if (r != CUDA_SUCCESS) return 0;
        quiesce();
        return 0;
    }
    if (!strcmp(c, "export") || !strcmp(c, "alias") || !strcmp(c, "hostnuma")) {
        /* Memory exported as a fabric handle; "alias": also mapped at a
         * second address; "hostnuma": host memory no GPU maps. */
        CUmemGenericAllocationHandle h = alloc_at(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000,
            strcmp(c, "hostnuma") ? CU_MEM_LOCATION_TYPE_DEVICE : CU_MEM_LOCATION_TYPE_HOST_NUMA);
        if (!strcmp(c, "alias") && w_map(0x20000000, SZ, 0, h, 0) != CUDA_SUCCESS) exit(3);
        CUmemFabricHandle fh;
        CUresult r = w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0);
        printf("export=%d\n", (int)r);
        quiesce();
        untouched(1);
        if (strcmp(c, "export")) {
            /* What "load" would do with it (see do_load). */
            int k = -1;
            for (int l = 0; k < 0 && l < n_lmaps; l++)
                if (lmaps[l].va == 0x10000000) k = l;
            printf("replace=%d\n", k < 0 ? -1 : (int)replace_alloc(k));
        }
        return 0;
    }
    if (!strcmp(c, "late_alias")) {
        /* Mapped a second time after "quiesce", before "release"; the
         * tool then rolls back with "load". */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
        CUmemFabricHandle fh;
        printf("export=%d\n", (int)w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        quiesce();
        late("map", h);
        char rep[512];
        do_release(rep, sizeof(rep), NULL);
        printf("release=%s\n", rep[0] ? rep : "ok");
        untouched(1);
        do_load(rep, sizeof(rep), NULL);
        printf("load=%s\n", rep);
        return 0;
    }
    if (!strcmp(c, "two_late_alias") || !strcmp(c, "two_partial")) {
        /* Two allocations exported as fabric handles, on a GPU with room
         * for no more (STUB_MAX_CREATES), then a "release" that fails and
         * the tool's rollback "load". "two_late_alias": the first is mapped
         * again after "quiesce", so "release" refuses before it drops
         * anything. "two_partial": "release" saves and frees the first,
         * then fails to copy the second (STUB_DTOH_FAIL). */
        CUmemGenericAllocationHandle h1 = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
        CUmemGenericAllocationHandle h2 = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x30000000);
        memset(stub_mem[2], 0x5a, SZ);
        CUmemFabricHandle fh;
        printf("export=%d", (int)w_export(&fh, h1, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        printf(" export2=%d\n", (int)w_export(&fh, h2, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        quiesce();
        if (!strcmp(c, "two_late_alias")) late("map", h1);
        char rep[512];
        if (!strcmp(c, "two_partial")) {
            /* A previous rollback already published both fabric handles.
             * A partial release must invalidate that publication too. */
            do_load(rep, sizeof(rep), NULL);
            if (strncmp(rep, "ok", 2) || n_pubs != 2) return 3;
        }
        do_release(rep, sizeof(rep), NULL);
        printf("release=%s\n", rep[0] ? rep : "ok");
        size_t same = 0;
        for (size_t i = 0; i < SZ; i++) same += stub_mem[2][i] == 0x5a;
        printf("second_untouched=%d\n", same == SZ);
        do_load(rep, sizeof(rep), NULL);
        printf("first_republished=%d\n",
               n_pubs == 2 && memcmp(pubs[0].old.data, pubs[0].cur.data, sizeof(pubs[0].cur.data)) != 0);
        printf("load=%s\n", rep);
        /* Both addresses map the app's memory, with its contents. */
        int k1 = -1, k2 = -1;
        for (int l = 0; l < n_lmaps; l++) {
            if (lmaps[l].va == 0x10000000) k1 = l;
            if (lmaps[l].va == 0x30000000) k2 = l;
        }
        size_t s1 = 0, s2 = 0;
        for (size_t i = 0; k1 >= 0 && k2 >= 0 && i < SZ; i++) {
            s1 += stub_mem[lmaps[k1].h][i] == 0x5a;
            s2 += stub_mem[lmaps[k2].h][i] == 0x5a;
        }
        printf("after_load creates=%d h1=%d h2=%d contents=%d\n", stub_creates, k1 < 0 ? -1 : (int)lmaps[k1].h,
               k2 < 0 ? -1 : (int)lmaps[k2].h, s1 == SZ && s2 == SZ);
        return 0;
    }
    if (!strcmp(c, "lease_refused")) {
        /* The tool (a child here) holds the launches, quiesces, and
         * sends "release" over the control socket; the app maps an alias
         * of its fabric export in between, so release refuses before it
         * changes anything. The tool then exits without a rollback: its
         * lease must still reopen the gates. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
        CUmemFabricHandle fh;
        printf("export=%d\n", (int)w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        fflush(stdout);
        start_ctl();
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]), close(down[1]);
            char b, rep[512] = "", r2[512] = "";
            int ok = request(getppid(), "hold", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok held") &&
                     request(getppid(), "quiesce", -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok quiesced");
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            request(getppid(), "release", -1, rep, sizeof(rep), NULL);
            if (write(up[1], strstr(rep, "mapped at 2 addresses") ? "r" : "x", 1) != 1) _exit(1);
            _exit(0);
        }
        close(up[1]), close(down[0]);  /* a child that exits early reads as EOF here, not a hang */
        char b = 0, rel = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        late("map", h);  /* held until the gates open, where a memory gate holds it */
        if (write(down[1], "x", 1) != 1 || read(up[0], &rel, 1) != 1) return 5;
        waitpid(k, NULL, 0);
        for (int i = 0; i < 300 && (lgate.closed | mgate.closed); i++) usleep(10000);
        printf("quiesced=%c release_refused=%d closed_after_exit=%d\n", b, rel == 'r', lgate.closed | mgate.closed);
        return 0;
    }
    if (!strcmp(c, "lease_untouched")) {
        /* An export unmapped while still referenced, before the tool
         * comes: the tool (a child here) holds the launches and sends
         * "release", refused before anything changed ("err shared
         * allocation ... unmapped"). It then exits without a rollback: its
         * lease must still reopen the gates. No app call in between, so no
         * gate can hold one. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
        CUmemFabricHandle fh;
        if (w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0) || w_unmap(0x10000000, SZ)) return 3;
        start_ctl();
        int up[2];
        if (pipe(up)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]);
            char rep[512] = "", r2[512] = "";
            int held = request(getppid(), "hold", -1, rep, sizeof(rep), NULL) == 0 && !strcmp(rep, "ok held");
            request(getppid(), "release", -1, r2, sizeof(r2), NULL);
            int refused = !strncmp(r2, "err shared allocation (id 1) was unmapped", 41);
            if (write(up[1], held ? "1" : "0", 1) != 1 || write(up[1], refused ? "r" : "x", 1) != 1)
                _exit(1);
            _exit(0);
        }
        close(up[1]);
        char b = 0, rel = 0;
        if (read(up[0], &b, 1) != 1 || read(up[0], &rel, 1) != 1) return 4;
        waitpid(k, NULL, 0);
        for (int i = 0; i < 300 && (lgate.closed | mgate.closed); i++) usleep(10000);
        printf("held=%c release_refused=%d closed_after_exit=%d\n", b, rel == 'r', lgate.closed | mgate.closed);
        return 0;
    }
    if (!strcmp(c, "moved") || !strcmp(c, "moved_mapfirst") || !strcmp(c, "unmapped") || !strcmp(c, "tempref") ||
        !strcmp(c, "relretain")) {
        /* Hostile app: exports an allocation as a fabric handle, imports
         * its own export and maps it, then moves the exporter's mapping
         * to another address: unmaps it and maps it again there
         * ("moved"), or maps it there first ("moved_mapfirst"), or only
         * unmaps it, still holding the handle ("unmapped"). Or it moves
         * it with a temporary reference: retains one, unmaps, releases
         * the temporary one and maps its own handle again ("tempref");
         * or, having released its own handle while mapped, retains one,
         * unmaps and maps the retained one there ("relretain"). Then a
         * checkpoint: quiesce, release, load, remap. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000), ih = 0;
        CUmemFabricHandle fh;
        printf("export=%d\n", (int)w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        printf("import=%d\n", (int)w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC));
        if (w_map(0x50000000, SZ, 0, ih, 0) != CUDA_SUCCESS) exit(3);
        if (!strcmp(c, "moved_mapfirst") && w_map(0x30000000, SZ, 0, h, 0) != CUDA_SUCCESS) exit(3);
        if (!strcmp(c, "tempref") || !strcmp(c, "relretain")) {
            CUmemGenericAllocationHandle t = 0;
            if (c[0] == 'r' && w_release(h) != CUDA_SUCCESS) exit(3);
            if (w_retain(&t, (void *)0x10000000) != CUDA_SUCCESS) exit(3);
            if (w_unmap(0x10000000, SZ) != CUDA_SUCCESS) exit(3);
            if (c[0] == 't' && w_release(t) != CUDA_SUCCESS) exit(3);
            if (w_map(0x30000000, SZ, 0, c[0] == 't' ? h : t, 0) != CUDA_SUCCESS) exit(3);
        } else if (w_unmap(0x10000000, SZ) != CUDA_SUCCESS) exit(3);
        if (!strcmp(c, "moved") && w_map(0x30000000, SZ, 0, h, 0) != CUDA_SUCCESS) exit(3);
        quiesce();
        if (!strcmp(c, "unmapped")) {
            /* What a peer's rollback "load" would get for that id. */
            CUmemGenericAllocationHandle x = 0;
            char r2[256];
            pthread_mutex_lock(&mu);
            fetch_import(getpid(), 1, 1, &x, r2, sizeof(r2));
            pthread_mutex_unlock(&mu);
            printf("refetch_gone=%d refetch_export_err=%d\n", !strncmp(r2, "err gone", 8), !strncmp(r2, "err export: ", 12));
            return 0;
        }
        char rep[512];
        do_release(rep, sizeof(rep), NULL);
        printf("release=%s\n", rep[0] ? rep : "ok");
        do_load(rep, sizeof(rep), NULL);
        printf("load=%s\n", rep);
        do_remap(rep, sizeof(rep), NULL);
        printf("remap=%s\n", rep);
        int down = 0;
        for (int j = 0; j < n_maps; j++) down += maps[j].down;
        printf("import_maps=%d down=%d sentinel=%d\n", n_maps, down, stub_imp_read(0x50000000) == 0x5a);
        return 0;
    }
    if (!strcmp(c, "coherent") || !strcmp(c, "reuse")) {
        /* The app exports an allocation as a fabric handle and imports
         * and maps its own export. "coherent": NCCL's way to register it,
         * a retain and its release, then a checkpoint; after the restore
         * the app maps its own handle again at a new address and writes
         * there, which its import must read. "reuse" (STUB_REUSE): two
         * such allocations, and two checkpoints, whose "load" hands out
         * the freed handle values again (swapped, the first time); then
         * the same write through the first one's handle. */
        int two = c[0] == 'r';
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000), h2 = 0, ih = 0, t = 0;
        CUmemFabricHandle fh;
        printf("export=%d", (int)w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        printf(" import=%d\n", (int)w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC));
        if (w_map(0x50000000, SZ, 0, ih, 0) != CUDA_SUCCESS) exit(3);
        if (two) {
            h2 = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x30000000);
            memset(stub_mem[2], 0x6b, SZ);
            if (w_export(&fh, h2, CU_MEM_HANDLE_TYPE_FABRIC, 0) || w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC) ||
                w_map(0x58000000, SZ, 0, ih, 0)) exit(3);
        } else if (w_retain(&t, (void *)0x10000000) != CUDA_SUCCESS || w_release(t) != CUDA_SUCCESS) exit(3);
        char rep[512];
        for (int cycle = 0; cycle < 1 + two; cycle++) {
            quiesce();
            do_release(rep, sizeof(rep), NULL);
            printf("release%d=%d ", cycle, !strncmp(rep, "ok", 2));
            do_load(rep, sizeof(rep), NULL);
            printf("load%d=%d ", cycle, !strncmp(rep, "ok", 2));
            do_remap(rep, sizeof(rep), NULL);
            printf("remap%d=%d\n", cycle, !strncmp(rep, "ok", 2));
            gate_open();
        }
        printf("a=%d b=%d", stub_imp_read(0x50000000), two ? stub_imp_read(0x58000000) : -1);
        unsigned char v[4] = { 0x77, 0x77, 0x77, 0x77 };
        if (w_map(0x60000000, SZ, 0, h, 0) != CUDA_SUCCESS || cuMemcpyHtoD_v2(0x60000000, v, sizeof(v))) exit(3);
        printf(" after_write=%d b_after=%d\n", stub_imp_read(0x50000000), two ? stub_imp_read(0x58000000) : -1);
        return 0;
    }
    if (!strcmp(c, "retaininflight")) {
        /* An app thread's retain of an exported allocation is inside the
         * driver, not recorded yet, when "quiesce" runs. */
        extern int stub_retain_block, stub_in_retain;
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
        CUmemFabricHandle fh;
        printf("export=%d\n", (int)w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        __atomic_store_n(&stub_retain_block, 1, __ATOMIC_SEQ_CST);
        pthread_t t;
        pthread_create(&t, NULL, retain_thread, NULL);
        for (int i = 0; i < 5000 && !__atomic_load_n(&stub_in_retain, __ATOMIC_SEQ_CST); i++) usleep(1000);
        printf("in_driver=%d\n", __atomic_load_n(&stub_in_retain, __ATOMIC_SEQ_CST));
        /* quiesce must not answer before that retain is recorded. */
        pthread_t q;
        pthread_create(&q, NULL, quiesce_thread, NULL);
        /* Handshake: quiesce is waiting for the state lock the retain
         * holds (glibc marks a contended mutex 2), not merely late. */
        int contended = 0;
        for (int i = 0; i < 1500 && !(contended = __atomic_load_n(&mu.__data.__lock, __ATOMIC_SEQ_CST) == 2); i++)
            usleep(1000);
        printf("contended=%d\n", contended);
        usleep(50000);
        printf("answered_in_flight=%d\n", __atomic_load_n(&quiesce_answered, __ATOMIC_SEQ_CST));
        __atomic_store_n(&stub_in_retain, 0, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        pthread_join(q, NULL);
        printf("quiesce=%s\n", quiesce_rep);
        if (lgate.closed | mgate.closed) gate_open();
        return 0;
    }
    if (!strcmp(c, "stale_cur_h")) {
        /* Review of #3996 (P2, 66b7137f1): an import the app released and
         * unmapped is done. The driver may hand its handle value out again
         * for a new allocation, which the app retains (UCX, NCCL): that
         * retain must not bring the done import back. */
        CUmemFabricHandle f1, f2;
        memset(&f1, 0x7e, sizeof(f1)); memset(&f2, 0x45, sizeof(f2));
        CUmemGenericAllocationHandle i1 = 0, i2 = 0;
        if (w_import(&i1, &f1, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x50000000, SZ, 0, i1, 0)) return 3;
        if (w_import(&i2, &f2, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x60000000, SZ, 0, i2, 0)) return 3;
        if (w_unmap(0x50000000, SZ) || w_release(i1)) return 3;  /* the first import is done */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        int carries = imps[0].cur_h != 0;
        /* The value it still carries, if any, is the one handed out again
         * (the stub cannot reuse an import's value: simulated). */
        if (carries) imps[0].cur_h = h;
        pthread_mutex_unlock(&mu);
        CUmemGenericAllocationHandle t = 0;
        if (w_retain(&t, (void *)0x10000000)) return 3;  /* UCX's registration retains it */
        pthread_mutex_lock(&mu);
        printf("n_imps=%d carries=%d live_after=%d\n", n_imps, carries, imp_live(0));
        pthread_mutex_unlock(&mu);
        quiesce();
        gate_open();
        return 0;
    }
    if (!strncmp(c, "importretain", 12)) {
        /* The app imports its own fabric export, maps it, and retains a
         * handle at the import's address that it keeps. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000), ih = 0, t = 0;
        CUmemFabricHandle fh;
        printf("export=%d\n", (int)w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        printf("import=%d\n", (int)w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC));
        if (w_map(0x50000000, SZ, 0, ih, 0) != CUDA_SUCCESS) exit(3);
        /* importretain_unmap (CodeRabbit): the app releases its import
         * handle first, then retains at the mapping and unmaps it: only
         * the retained handle keeps the import. _unmap_rel: it releases
         * that retain too. */
        int um = !strncmp(c, "importretain_unmap", 18);
        if (um && w_release(ih) != CUDA_SUCCESS) exit(3);
        printf("retain=%d\n", (int)w_retain(&t, (void *)0x50000000));
        if (um && w_unmap(0x50000000, SZ) != CUDA_SUCCESS) exit(3);
        if (!strcmp(c, "importretain_rel") || !strcmp(c, "importretain_unmap_rel"))
            w_release(t);  /* released at once (NCCL's registration): still checkpoints */
        quiesce();
        return 0;
    }
    if (!strcmp(c, "lastref") || !strcmp(c, "heldretain") || !strcmp(c, "unmap_late") || !strcmp(c, "late_import")) {
        /* "lastref": the app imports and maps its own fabric export, then
         * unmaps and releases the exporter's allocation (the import keeps
         * the memory). "heldretain": the app retains a second reference
         * to its export and keeps it. "unmap_late": the app unmaps its
         * export after "quiesce", keeping the handle. "late_import": it
         * imports another node's memory after "quiesce". Then a
         * checkpoint, rolled back with "load" if "release" refuses. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000), ih = 0, t = 0;
        CUmemFabricHandle fh;
        printf("export=%d\n", (int)w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0));
        if (!strcmp(c, "lastref") && (w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC) ||
                                      w_map(0x50000000, SZ, 0, ih, 0) || w_unmap(0x10000000, SZ) || w_release(h)))
            exit(3);
        if (!strcmp(c, "heldretain") && w_retain(&t, (void *)0x10000000)) exit(3);
        quiesce();
        if (!strcmp(c, "unmap_late")) late("unmap", 0);
        if (!strcmp(c, "late_import")) late("import", 0);
        char rep[512];
        do_release(rep, sizeof(rep), NULL);
        printf("release=%s\n", rep[0] ? rep : "ok");
        untouched(1);
        do_load(rep, sizeof(rep), NULL);
        printf("load=%s\n", rep);
        return 0;
    }
    if (!strcmp(c, "peerlive")) {
        /* Another process exports an allocation as a fabric handle; this
         * one imports and maps it. "quiesce" passes; then the exporter
         * unmaps and releases its allocation (this import keeps the
         * memory), and "quiesce" must refuse: the exporter cannot give
         * it back. */
        int up[2], down[2];
        CUmemFabricHandle fh;
        if (pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]), close(down[1]);
            CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
            char b;
            if (w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0) || write(up[1], &fh, sizeof(fh)) != sizeof(fh) ||
                read(down[0], &b, 1) != 1 || w_unmap(0x10000000, SZ) || w_release(h) || write(up[1], "d", 1) != 1)
                _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]), close(down[0]);  /* a child that exits early gives EOF, not a hang */
        CUmemGenericAllocationHandle ih = 0;
        char b;
        int rc = 0;
        if (read(up[0], &fh, sizeof(fh)) != sizeof(fh)) rc = 4;
        else if (w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x50000000, SZ, 0, ih, 0)) rc = 3;
        if (!rc) {
            printf("peer=%d\n", imps[0].peer == k);
            quiesce();
            gate_open();
            if (write(down[1], "x", 1) != 1 || read(up[0], &b, 1) != 1) rc = 5;
            else quiesce();  /* the child stays alive through this second "live" */
        }
        kill(k, SIGKILL);
        waitpid(k, NULL, 0);
        return rc;
    }
    if (!strcmp(c, "peerfree_late") || !strcmp(c, "peerkeep_late") || !strcmp(c, "peerdrop_late")) {
        /* The 13th review: another process exports an allocation as a
         * fabric handle; this one imports and maps it, and keeps it. This
         * one quiesces; then the exporter's app unmaps and releases its
         * last mapping and handle (this import keeps the memory alive), and
         * the exporter quiesces: once a process has quiesced, its app's
         * unmap and release wait at its memory gate until it resumes. Then
         * this process releases, loads and remaps. A remap that answers
         * "ok" must leave the import mapped and reading the exporter's
         * data; one that cannot must fail. "peerkeep_late", the control:
         * the exporter keeps its allocation, and the remap must succeed
         * and read it. The allocation's bytes are shared memory, so the
         * import here reads what the exporter's process wrote. */
        int keep = !strcmp(c, "peerkeep_late"), drop = !strcmp(c, "peerdrop_late");
        int up[2], down[2];
        CUmemFabricHandle fh;
        unsigned char *shm = mmap(NULL, SZ, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_ANONYMOUS, -1, 0);
        if (shm == MAP_FAILED || pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]), close(down[1]);
            CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
            memcpy(shm, stub_mem[h], SZ);
            free(stub_mem[h]);
            stub_mem[h] = shm;
            char b, rep[512];
            if (w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0) || write(up[1], &fh, sizeof(fh)) != sizeof(fh) ||
                read(down[0], &b, 1) != 1)
                _exit(1);
            if (!keep && (w_unmap(0x10000000, SZ) || w_release(h))) _exit(1);
            do_quiesce(rep, sizeof(rep));
            if (strncmp(rep, "ok", 2)) gate_open();  /* refused: the tool rolls back */
            char out[256] = "";
            snprintf(out, sizeof(out), "%s", rep[0] ? rep : "ok");
            if (write(up[1], out, sizeof(out)) != sizeof(out)) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]), close(down[0]);
        CUmemGenericAllocationHandle ih = 0;
        char b, rep[512];
        int rc = 0;
        if (read(up[0], &fh, sizeof(fh)) != sizeof(fh)) rc = 4;
        else if (w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x50000000, SZ, 0, ih, 0)) rc = 3;
        int ek = ((unsigned char *)&fh)[0] - 0x40;  /* the exporter's allocation (see the stub's import) */
        if (!rc && ek >= 1 && ek <= 16) stub_mem[ek] = shm;  /* the stub's NH */
        if (!rc) {
            printf("peer_resolved=%d\n", n_imps == 1 && imps[0].peer == k);
            /* "peerdrop_late": this import goes first, so no one maps the
             * exporter's allocation when it frees it. */
            if (drop && (w_unmap(0x50000000, SZ) || w_release(ih))) rc = 6;
            quiesce();
            char xr[256];
            if (write(down[1], "x", 1) != 1 || read(up[0], xr, sizeof(xr)) != sizeof(xr)) rc = 5;
            else {
                b = !strncmp(xr, "ok", 2);
                for (char *q = xr; *q; q++) if (*q == ' ') *q = '_';
                printf("exporter_quiesce=%s\n", xr);
            }
        }
        if (!rc && !b) {
            /* The exporter refused before any rank released: the tool
             * rolls back, and this import still reads the original bytes. */
            gate_open();
            printf("rolled_back=1 readable=%d\n", stub_imp_read(0x50000000) == 0x5a);
            rc = -1;
        }
        if (!rc) {
            do_release(rep, sizeof(rep), NULL);
            printf("release=%s\n", rep[0] ? rep : "ok");
            do_load(rep, sizeof(rep), NULL);
            printf("load=%s\n", rep);
            do_remap(rep, sizeof(rep), NULL);
            printf("remap_ok=%d\n", !strncmp(rep, "ok", 2));
            for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
            printf("remap_reply=%s\n", rep);
            int down_ = 0;
            for (int j = 0; j < n_maps; j++) down_ += maps[j].down;
            printf("mapped=%d readable=%d\n", n_maps > 0 && !down_, stub_imp_read(0x50000000) == 0x5a);
        }
        kill(k, SIGKILL);
        waitpid(k, NULL, 0);
        return rc < 0 ? 0 : rc;
    }
    if (!strcmp(c, "peermutual")) {
        /* Two processes import each other's fabric export. This one
         * quiesces; the other frees its export (this import keeps the
         * memory) and quiesces: it asks this one, which answers while it
         * holds its own importer records. No deadlock, and a refusal. */
        int up[2], down[2];
        CUmemFabricHandle fp, fc;
        if (pipe(up) || pipe(down)) return 3;
        CUmemGenericAllocationHandle hp = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x20000000);
        if (w_export(&fp, hp, CU_MEM_HANDLE_TYPE_FABRIC, 0)) return 3;
        start_ctl();
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]), close(down[1]);
            /* A process of its own (CodeRabbit): none of the parent's
             * records, so its import must be resolved by asking it. */
            pthread_mutex_lock(&mu);
            n_xregs = n_lmaps = n_fexps = n_exps = n_xpeers = n_imps = n_maps = 0;
            pthread_mutex_unlock(&mu);
            start_ctl();
            CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000), ih = 0;
            char b, rep[512], out[256] = "";
            if (w_export(&fc, h, CU_MEM_HANDLE_TYPE_FABRIC, 0) || write(up[1], &fc, sizeof(fc)) != sizeof(fc) ||
                w_import(&ih, &fp, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x60000000, SZ, 0, ih, 0) ||
                read(down[0], &b, 1) != 1 || w_unmap(0x10000000, SZ) || w_release(h))
                _exit(1);
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);
            do_quiesce(rep, sizeof(rep));
            clock_gettime(CLOCK_MONOTONIC, &t1);
            long ms = (t1.tv_sec - t0.tv_sec) * 1000 + (t1.tv_nsec - t0.tv_nsec) / 1000000;
            for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
            snprintf(out, sizeof(out), "%ld %s %d", ms, rep[0] ? rep : "ok", n_imps ? imps[0].peer : -1);
            if (write(up[1], out, sizeof(out)) != sizeof(out)) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]), close(down[0]);
        CUmemGenericAllocationHandle ih = 0;
        char xr[256];
        int rc = 0;
        if (read(up[0], &fc, sizeof(fc)) != sizeof(fc)) rc = 4;
        else if (w_import(&ih, &fc, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x50000000, SZ, 0, ih, 0)) rc = 3;
        if (!rc) {
            quiesce();
            long ms = -1;
            int cpeer = 0;
            char r[200] = "";
            if (write(down[1], "x", 1) != 1 || read(up[0], xr, sizeof(xr)) != sizeof(xr) ||
                sscanf(xr, "%ld %199s %d", &ms, r, &cpeer) != 3)
                rc = 5;
            else  /* each import names the other process */
                printf("exporter_ms=%ld exporter_quiesce=%s child_import_names_parent=%d parent_import_names_child=%d\n",
                       ms, r, cpeer == getpid(), n_imps && imps[0].peer == k);
        }
        kill(k, SIGKILL);
        waitpid(k, NULL, 0);
        return rc;
    }
    if (!strcmp(c, "import")) {
        CUmemFabricHandle fh;
        memset(&fh, 0x7e, sizeof(fh));
        CUmemGenericAllocationHandle h = 0;
        alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        CUresult r = w_import(&h, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
        printf("import=%d\n", (int)r);
        quiesce();
        untouched(1);
        return 0;
    }
    if (!strcmp(c, "changed_alone") || !strcmp(c, "changed_peer") || !strcmp(c, "changed_peer_no")) {
        /* Review of #3996 (P2): an export (an fd, id 1) the app unmapped
         * but still holds. "changed_alone": no process ever asked for
         * it; "changed_peer": a peer resolved it ("live") and still maps
         * its import; "changed_peer_no": a peer resolved it and maps
         * nothing of it now. Only the peer that maps it refuses: the
         * driver's checkpoint keeps memory the app holds unmapped. */
        int peer = strcmp(c, "changed_alone") != 0, maps_it = !strcmp(c, "changed_peer");
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        unsigned long long id = xreg_id(0x10000000, 0);  /* exported as an fd */
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2];
        pid_t k = 0;
        if (pipe(up)) return 3;
        if (peer && (k = fork()) < 0) return 3;
        if (peer && !k) {
            close(up[0]);
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = 0;
            if (maps_it) {
                PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = id, .app_released = 1 }));
                PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0 }));
            }
            pthread_mutex_unlock(&mu);
            char rep[64] = "";
            snprintf(rep, sizeof(rep), "live %llu", id);
            char r2[64] = "";
            int ok = request(getppid(), rep, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            if (write(up[1], ok ? "1" : "0", 1) != 1) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]);
        char b = '1';
        if (peer && read(up[0], &b, 1) != 1) return 4;
        if (w_unmap(0x10000000, SZ)) return 3;  /* the app keeps h */
        int changed = 0;
        for (int x = 0; x < n_xregs; x++) changed += xregs[x].changed == h;
        printf("resolved=%c changed=%d peer=%d\n", b, changed, (int)k);
        quiesce();
        gate_open();
        printf("xpeers_left=%d\n", n_xpeers);
        if (k) { kill(k, SIGKILL); waitpid(k, NULL, 0); }
        return 0;
    }
    if (!strcmp(c, "zombie_peer")) {
        /* Review of #3996 (P3): a peer that resolved our export and then
         * exited, not yet reaped (a zombie: it maps nothing), must not
         * leave every later quiesce busy. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        unsigned long long id = xreg_id(0x10000000, 0);
        pthread_mutex_unlock(&mu);
        start_ctl();
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            char rq[64], r2[64] = "";
            snprintf(rq, sizeof(rq), "live %llu", id);
            _exit(request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok") ? 0 : 1);
        }
        char path[64], st = 0;
        snprintf(path, sizeof(path), "/proc/%d/stat", (int)k);
        for (int i = 0; i < 1000 && st != 'Z'; i++) {
            FILE *f = fopen(path, "r");
            char line[512] = "";
            if (f) { if (!fgets(line, sizeof(line), f)) line[0] = 0; fclose(f); }
            char *q = strrchr(line, ')');
            st = q && q[1] ? q[2] : 0;
            if (st != 'Z') usleep(10000);
        }
        printf("zombie=%d recorded=%d\n", st == 'Z', n_xpeers);
        if (w_unmap(0x10000000, SZ) || w_release(h)) return 3;  /* freed: the id dies */
        quiesce();
        gate_open();
        printf("xpeers_left=%d\n", n_xpeers);
        waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "busy_exporter")) {
        /* Review of #3996 (P2): another process on this node is asked
         * whether it exported a fabric handle and answers "err busy" (its
         * state lock is held). Its answer is not "not ours": the import
         * must not be taken for memory of another node. */
        int up[2];
        if (pipe(up)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]);
            start_ctl();
            pthread_mutex_lock(&mu);  /* held: its control thread answers "err busy" */
            if (write(up[1], "1", 1) != 1) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]);
        char b;
        if (read(up[0], &b, 1) != 1) return 4;
        CUmemFabricHandle fh;
        memset(&fh, 0x7e, sizeof(fh));
        CUmemGenericAllocationHandle ih = 0;
        if (w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x50000000, SZ, 0, ih, 0)) return 3;
        printf("peer=%d\n", n_imps ? imps[0].peer : -1);
        quiesce();
        gate_open();
        kill(k, SIGKILL);
        waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "verify_noreg")) {
        /* Review of #3996 (P3): NVSNAP_GPUSHARE_VERIFY=1 logs shared
         * allocations at quiesce; it must not register an allocation
         * nobody exported (a record with h set, which every check skips). */
        alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        quiesce();
        gate_open();
        printf("xregs=%d\n", n_xregs);
        return 0;
    }
    if (!strcmp(c, "rtn_new_remote")) {
        /* Re-review of #3996: a handle value the driver hands out at
         * remap (here the fabric-map import, remote_fetch) is a new
         * handle: an old retain record of that value (unproven) no
         * longer stands for it, as at w_import. */
        CUmemFabricHandle old, cur;
        memset(&old, 0x7e, sizeof(old));
        memset(&cur, 0x41, sizeof(cur));  /* the stub imports it as handle 201 */
        pthread_mutex_lock(&mu);
        PUSH(fmap, ((struct fabmap){ old, cur }));
        PUSH(imps, ((struct imp){ .app_h = 300, .cur_h = 300, .peer = 0, .fab = 1, .fh = old, .released = 1 }));
        PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0, .down = 1 }));
        PUSH(rtns, ((struct rtn){ 201, 1, 1 }));  /* an earlier handle with that value, retained unproven */
        int before = rtn_held(201);
        pthread_mutex_unlock(&mu);
        char rep[512];
        do_remap(rep, sizeof(rep), NULL);
        printf("remap_ok=%d cur=%llu held_before=%d held_after=%d\n", !strncmp(rep, "ok", 2),
               (unsigned long long)imps[0].cur_h, before, rtn_held(201));
        return 0;
    }
    if (!strcmp(c, "deadipc_mixed")) {
        /* Review of #3996 (P3): remap proves "CUDA IPC opens only" again
         * for a dead_ipc import; one also mapped by cuMemMap (after the
         * quiesce that proved it) fails the remap, never gets the dead
         * allocation. */
        pthread_mutex_lock(&mu);
        PUSH(imps, ((struct imp){ .app_h = 300, .cur_h = 300, .peer = getpid(), .key = 77, .app_released = 1,
                                  .released = 1, .dead_ipc = 1 }));
        PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0, .ipc = 1, .down = 1, .nacc = 1, .acc = { rw_on(0) } }));
        PUSH(maps, ((struct map){ .va = 0x60000000, .size = SZ, .imp = 0, .ipc = 0, .down = 1, .nacc = 1, .acc = { rw_on(0) } }));
        pthread_mutex_unlock(&mu);
        char rep[512];
        do_remap(rep, sizeof(rep), NULL);
        for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
        printf("remap=%s mapped=%d\n", rep, (stub_h_at(0x50000000, SZ) != 0) + (stub_h_at(0x60000000, SZ) != 0));
        return 0;
    }
    if (!strcmp(c, "ipc_gone") || !strcmp(c, "fab_gone")) {
        /* fab_gone (CodeRabbit): the same through a released fabric
         * import mapped by cuMemMap, not a CUDA IPC open. */
        int fab = c[0] == 'f';
        /* Review of #3996 (P3): a CUDA IPC open (w_ipc_open) released at
         * "release" whose exporter answers "err gone" at "remap". Quiesce
         * refuses that case first (the exporter's "maps", the importer's
         * "live"); a remap that meets it anyway must fail, never leave
         * the mapping reserved and empty and answer ok. */
        pthread_mutex_lock(&mu);
        PUSH(imps, ((struct imp){ .app_h = 300, .cur_h = 300, .peer = getpid(), .key = 77, .app_released = 1,
                                  .released = 1, .fab = fab }));
        PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0, .ipc = !fab, .down = 1 }));
        pthread_mutex_unlock(&mu);
        char rep[512];
        do_remap(rep, sizeof(rep), NULL);
        for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
        printf("remap=%s\n", rep);
        return 0;
    }
    if (!strcmp(c, "silent_exporter")) {
        /* Review of #3996: a live process on this node listens on a
         * gpushare control socket but answers nothing (it accepts and
         * closes). It may be the exporter: its silence is not "not ours",
         * and on the fabric path the import must not pass as another
         * node's memory. */
        int up[2];
        if (pipe(up)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]);
            struct sockaddr_un a;
            socklen_t len = sock_addr(getpid(), &a);
            int l = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
            if (l < 0 || bind(l, (struct sockaddr *)&a, len) || listen(l, 16)) _exit(1);
            if (write(up[1], "1", 1) != 1) _exit(1);
            for (;;) { int s = accept(l, NULL, NULL); if (s >= 0) close(s); }
        }
        close(up[1]);
        char b;
        if (read(up[0], &b, 1) != 1) return 4;
        CUmemFabricHandle fh;
        memset(&fh, 0x7e, sizeof(fh));
        CUmemGenericAllocationHandle ih = 0;
        if (w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x50000000, SZ, 0, ih, 0)) return 3;
        printf("peer=%d\n", n_imps ? imps[0].peer : -1);
        quiesce();
        gate_open();
        kill(k, SIGKILL);
        waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "ipc_dead")) {
        /* UCX's cuda_ipc cache: a peer opened this process's allocation
         * by CUDA IPC and keeps the mapping cached after this process
         * frees it, never touching it again (Option B, struct imp,
         * dead_ipc). IPC_FREE: how this process lets go of it, "free"
         * (cuMemFree: proven), "unmap" (unmap and release: not proven),
         * "none" (it stays live). IPC_MAPS: the peer's mappings of its
         * import, "ipc", "two" (two CUDA IPC opens of it), "cumem" (a
         * cuMem mapping), "mixed" (one of each). The peer then quiesces,
         * releases and remaps, and with "two" closes the first range. */
        const char *how = getenv("IPC_FREE"), *maps_kind = getenv("IPC_MAPS");
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        PUSH(vallocs, ((struct valloc){ 0x10000000, SZ, h, 0, 0, NULL, NULL }));
        n_lmaps = 0;
        unsigned long long id = xreg_id(0x10000000, h);  /* cuIpcGetMemHandle's id */
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]); close(down[1]);
            prctl(PR_SET_PDEATHSIG, SIGKILL);  /* never outlives a probe killed by a timeout */
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = n_vallocs = 0;
            PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = id, .app_released = 1 }));
            struct map m = { .va = 0x50000000, .size = SZ, .imp = 0, .ipc = strcmp(maps_kind, "cumem") != 0,
                             .nacc = 1, .acc = { rw_on(0) } };
            PUSH(maps, m);
            if (!strcmp(maps_kind, "two") || !strcmp(maps_kind, "mixed")) {
                m.va = 0x60000000;
                m.ipc = !strcmp(maps_kind, "two");
                PUSH(maps, m);
            }
            pthread_mutex_unlock(&mu);
            char rq[64], r2[64] = "", b, rep[512], out[1024] = "", t[512];
            snprintf(rq, sizeof(rq), "live %llu", id);
            int ok = request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            do_quiesce(rep, sizeof(rep));  /* after the exporter let go of it */
            for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
            snprintf(out, sizeof(out), "importer_quiesce=%s", rep[0] ? rep : "ok");
            if (!strncmp(rep, "ok", 2)) {
                int c0 = stub_creates;
                pthread_t closer;
                int closer_waited = 0;  /* the close was seen waiting in the memory gate */
                if (getenv("IPC_CLOSE_DURING")) {  /* the app closes it while the checkpoint holds the gate */
                    pthread_create(&closer, NULL, ipc_closer, NULL);
                    for (int w = 0; w < 5000 && !closer_waited; w++) {
                        pthread_mutex_lock(&gate_mu);
                        closer_waited = mgate.waiting > 0;
                        pthread_mutex_unlock(&gate_mu);
                        if (!closer_waited) usleep(1000);
                    }
                }
                do_release(rep, sizeof(rep), NULL);
                snprintf(t, sizeof(t), " release_ok=%d", !strncmp(rep, "ok", 2));
                strcat(out, t);
                fv_oom("remap", 1);
                do_remap(rep, sizeof(rep), NULL);
                fv_oom("remap", 0);
                for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
                /* Each range, granule by granule (STUB_GRAN): what is
                 * mapped there. dead: all of it the dead allocation. */
                size_t g = getenv("STUB_GRAN") ? strtoull(getenv("STUB_GRAN"), NULL, 0) : SZ;
                int mapped5 = 0, dead5 = 0, mapped6 = 0, dead6 = 0;
                /* The dead allocation: one this process created, at remap. */
                CUmemGenericAllocationHandle dh = stub_h_at(0x50000000, g);
                if (dh < (CUmemGenericAllocationHandle)c0 + 1 || dh > 16) dh = 0;
                for (size_t o = 0; o < SZ; o += g) {
                    CUmemGenericAllocationHandle a = stub_h_at(0x50000000 + o, g), b6 = stub_h_at(0x60000000 + o, g);
                    mapped5 += a != 0, dead5 += a && a == dh;
                    mapped6 += b6 != 0, dead6 += b6 && b6 == dh;
                }
                int down5 = 0;
                for (int j = 0; j < n_maps; j++) down5 += maps[j].down;
                snprintf(t, sizeof(t), " remap=%s granules=%d mapped5=%d dead5=%d mapped6=%d dead6=%d maps_down=%d "
                         "dead_created=%d", rep, (int)(SZ / g), mapped5, dead5, mapped6, dead6, down5, stub_creates - c0);
                strcat(out, t);
                if (getenv("IPC_CLOSE_DURING")) {
                    gate_open();
                    pthread_join(closer, NULL);
                    int left = 0;
                    for (size_t o = 0; o < SZ; o += g) left += stub_h_at(0x50000000 + o, g) != 0;
                    snprintf(t, sizeof(t), " closer_waited=%d close_during=%d left_after_close_during=%d n_maps_after=%d",
                             closer_waited, (int)ipc_close_r, left, n_maps);
                    strcat(out, t);
                    dh = 0;  /* closed: no second checkpoint of it */
                }
                if (getenv("IPC_RETRY_AND_CLOSE")) {  /* the remap failed part way: a retry, then the app's close */
                    char rr[512];
                    do_remap(rr, sizeof(rr), NULL);
                    gate_open();
                    CUresult cr = w_ipc_close(0x50000000);
                    int left = 0;
                    for (size_t o = 0; o < SZ; o += g) left += stub_h_at(0x50000000 + o, g) != 0;
                    snprintf(t, sizeof(t), " remap_retry_ok=%d close=%d left_after_close=%d n_maps=%d",
                             !strncmp(rr, "ok", 2), (int)cr, left, n_maps);
                    strcat(out, t);
                }
                if (getenv("IPC_CLOSE_TWICE") && !strncmp(rep, "ok", 2)) {  /* "resume", then a close, retried */
                    gate_open();
                    fv_oom("close1", 1);
                    CUresult c1 = w_ipc_close(0x50000000);
                    fv_oom("close1", 0);
                    int kept = n_maps, left1 = 0;
                    for (size_t o = 0; o < SZ; o += g) left1 += stub_h_at(0x50000000 + o, g) != 0;
                    CUresult c2 = w_ipc_close(0x50000000);
                    int left = 0;
                    for (size_t o = 0; o < SZ; o += g) left += stub_h_at(0x50000000 + o, g) != 0;
                    snprintf(t, sizeof(t), " close1=%d maps_after_close1=%d mapped_after_close1=%d close2=%d afrees=%d "
                             "left_after_closes=%d maps_after_closes=%d", (int)c1, kept, left1, (int)c2, stub_afrees, left,
                             n_maps);
                    strcat(out, t);
                    dh = 0;
                }
                if (getenv("IPC_FAILED_REMAP_RELEASE")) {  /* the remap failed part way: the rollback's release */
                    int rel0 = stub_releases;
                    do_release(rep, sizeof(rep), NULL);
                    int left = 0;
                    for (size_t o = 0; o < SZ; o += g) left += stub_h_at(0x50000000 + o, g) != 0;
                    int dead_held = 0;
                    for (int d = 0; d < MAX_DEV; d++) dead_held += dead_h[d] != 0;
                    snprintf(t, sizeof(t), " release_after_failed_remap_ok=%d left_after_release=%d dead_held=%d "
                             "released_after_failed_remap=%d", !strncmp(rep, "ok", 2), left, dead_held,
                             stub_releases - rel0);
                    strcat(out, t);
                    dh = 0;
                }
                if (dh) {  /* each granule reads the dead allocation, with GPU 0's access */
                    stub_mem[dh][0] = 0x3c;
                    int reads = 0;
                    for (size_t o = 0; o < SZ; o += g) reads += stub_read(0x50000000 + o, g) == 0x3c;
                    snprintf(t, sizeof(t), " dead_reads=%d", reads);
                    strcat(out, t);
                }
                if (!strcmp(maps_kind, "ipc") && dh) {
                    /* A second checkpoint: "release" unmaps the dead
                     * allocation and releases it (ours, not the app's);
                     * "remap" creates it again. */
                    int rel0 = stub_releases, c1 = stub_creates, left = 0, deadleft = 0, reads = 0;
                    if (getenv("IPC_ACC_SWAP")) {  /* the app's access change moved another device to acc[0] */
                        pthread_mutex_lock(&mu);
                        maps[0].acc[0].location.id = 1;
                        pthread_mutex_unlock(&mu);
                    }
                    fv_oom("release2", 1);
                    do_release(rep, sizeof(rep), NULL);
                    fv_oom("release2", 0);
                    for (size_t o = 0; o < SZ; o += g) {
                        left += stub_h_at(0x50000000 + o, g) != 0;
                        deadleft += stub_h_at(0x50000000 + o, g) == dh;
                    }
                    snprintf(t, sizeof(t), " release2_ok=%d left_after_release2=%d dead_after_release2=%d released2=%d",
                             !strncmp(rep, "ok", 2), left, deadleft, stub_releases - rel0);
                    strcat(out, t);
                    do_remap(rep, sizeof(rep), NULL);
                    left = 0;
                    for (size_t o = 0; o < SZ; o += g) {
                        left += stub_h_at(0x50000000 + o, g) != 0;
                        reads += stub_read(0x50000000 + o, g) == 0x3c;
                    }
                    snprintf(t, sizeof(t), " remap2_ok=%d mapped_after_remap2=%d reads_after_remap2=%d created2=%d",
                             !strncmp(rep, "ok", 2), left, reads, stub_creates - c1);
                    strcat(out, t);
                    if (getenv("IPC_CLOSE_AFTER")) {  /* "resume" (or a rollback), then the app closes it */
                        gate_open();
                        CUresult cr = w_ipc_close(0x50000000);
                        left = 0;
                        for (size_t o = 0; o < SZ; o += g) left += stub_h_at(0x50000000 + o, g) != 0;
                        snprintf(t, sizeof(t), " close2=%d left_after_close2=%d maps_after_close2=%d", (int)cr, left,
                                 n_maps);
                        strcat(out, t);
                    }
                }
                if (!strcmp(maps_kind, "two") && !strncmp(rep, "ok", 2)) {
                    gate_open();  /* "resume": the app's close waits in the memory gate until then */
                    int rel0 = stub_releases;
                    CUresult cr = w_ipc_close(0x50000000);
                    int left5 = 0, kept6 = 0;
                    for (size_t o = 0; o < SZ; o += g) {
                        left5 += stub_h_at(0x50000000 + o, g) != 0;
                        kept6 += stub_h_at(0x60000000 + o, g) == dh;
                    }
                    snprintf(t, sizeof(t), " close=%d left5=%d kept6=%d dead_released=%d n_maps=%d", (int)cr, left5,
                             kept6, stub_releases - rel0, n_maps);
                    strcat(out, t);
                }
            }
            if (write(up[1], out, sizeof(out)) != sizeof(out)) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]); close(down[0]);
        char b = 0, iq[1024] = "";
        if (read(up[0], &b, 1) != 1) return 4;
        int free_r = !strcmp(how, "free") ? (int)w_free(0x10000000) : 0;  /* a failed free returns its error */
        if (!strcmp(how, "unmap") && (w_unmap(0x10000000, SZ) || w_release(h))) return 3;
        char rep[512];
        do_quiesce(rep, sizeof(rep));
        for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
        printf("resolved=%c exporter_quiesce=%s free_r=%d\n", b, rep[0] ? rep : "ok", free_r);
        gate_open();  /* the peer's refetch of a live one needs this process's control thread, not its gates */
        if (write(down[1], "x", 1) != 1 || read(up[0], iq, sizeof(iq)) != sizeof(iq)) return 5;
        printf("%s\n", iq);
        kill(k, SIGKILL); waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "restore_fold")) {
        /* Review of f21746882 (P2): records folded, then a restore: every
         * recorded start time differs. The importer still maps one id,
         * which this process frees after "load": quiesce must ask it. */
        int nid = 4097, keep = 5;
        unsigned long long *ids = calloc(nid, sizeof(*ids));
        pthread_mutex_lock(&mu);
        for (int i = 0; ids && i < nid; i++) ids[i] = xreg_id(0x100000000ULL + (CUdeviceptr)i * SZ, 0);
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2], down[2];
        pid_t parent = getpid();
        if (!ids || pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]); close(down[1]);
            if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != parent) _exit(1);
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = n_vallocs = 0;
            PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = ids[keep], .app_released = 1 }));
            PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0, .nacc = 1, .acc = { rw_on(0) } }));
            pthread_mutex_unlock(&mu);
            for (int i = 0; i < nid; i++) {
                char rq[64], r2[64] = "";
                snprintf(rq, sizeof(rq), "live %llu", ids[i]);
                request(getppid(), rq, -1, r2, sizeof(r2), NULL);
            }
            char b;
            if (write(up[1], "1", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        close(up[1]); close(down[0]);
        char b = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        pthread_mutex_lock(&mu);
        printf("folded=%d\n", n_xanys);
        /* What /proc reports for the importer after a restore. */
        for (int i = 0; i < n_xanys; i++) xanys[i].start += 4242;
        for (int i = 0; i < n_xpeers; i++) xpeers[i].start += 4242;
        pthread_mutex_unlock(&mu);
        __atomic_store_n(&self_start, 1, __ATOMIC_SEQ_CST);  /* do_load sees a restore */
        char rep[512];
        do_load(rep, sizeof(rep), NULL);
        unsigned long long left = 0;
        for (int i = 0; i < n_xanys; i++) left |= xanys[i].start;
        for (int i = 0; i < n_xpeers; i++) left |= xpeers[i].start;
        pthread_mutex_lock(&mu);
        while (n_xregs) xreg_del(n_xregs - 1);  /* freed after the restore */
        pthread_mutex_unlock(&mu);
        do_quiesce(rep, sizeof(rep));
        printf("starts_after_load=%llu\nquiesce=%s\n", left, rep[0] ? rep : "ok");
        gate_open();
        if (write(down[1], "x", 1) != 1) return 5;
        waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "fold_peer")) {
        /* A folded process that answers "ids" with $IDS_REPLY and "maps"
         * with $MAPS_REPLY ("no"), and counts the "ids" it is asked.
         * $FOLDS: how many such processes ($ASK_SECS: the bound on asking
         * them all). $NREC: records of each (XPEER_MAX + 1: they fold).
         * $OOM: allocations that fail as they are recorded. $CLEAN: they
         * are of live ids; $UNMAP=before|after: the first (an fd export)
         * changes (the app unmaps it) before or after they fold; $REFOLD:
         * then XPEER_MAX + 1 dead ones fold again. $REUSED: folded with
         * another start time (an importer that exited, its pid reused),
         * then (REUSED=1) the new process records dead id 5000.
         * $PROC_FAIL: its /proc stat cannot be read that many times. */
        int nf = getenv("FOLDS") ? atoi(getenv("FOLDS")) : 1, clean = getenv("CLEAN") != NULL;
        int nrec = getenv("NREC") ? atoi(getenv("NREC")) : XPEER_MAX + 1, reused = getenv("REUSED") != NULL;
        const char *unmap = getenv("UNMAP") ? getenv("UNMAP") : "";
        const char *maps_reply = getenv("MAPS_REPLY") ? getenv("MAPS_REPLY") : "no";
        pid_t kids[8], parent = getpid();
        int die[2], cnt[2];
        if (pipe(die) || pipe(cnt)) return 3;
        static unsigned long long live_ids[XPEER_MAX + 1];
        if (clean) {  /* ids of this process's exports, all live; the first an fd export */
            alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
            pthread_mutex_lock(&mu);
            live_ids[0] = xreg_id(0x10000000, 0);
            for (int i = 1; i <= XPEER_MAX; i++) live_ids[i] = xreg_id(0x100000000ULL + (CUdeviceptr)i * SZ, 0);
            pthread_mutex_unlock(&mu);
        }
        if (!strcmp(unmap, "before") && w_unmap(0x10000000, SZ)) return 3;  /* the app keeps the handle */
        for (int f = 0; f < nf && f < 8; f++) {
            int up[2];
            if (pipe(up)) return 3;
            pid_t k = fork();
            if (k < 0) return 3;
            if (!k) {
                close(up[0]);
                close(die[1]);
                close(cnt[0]);
                /* Never outlives the probe, even one killed before this. */
                if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != parent) _exit(1);
                struct sockaddr_un a;
                socklen_t len = sock_addr(getpid(), &a);
                int l = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
                if (l < 0 || bind(l, (struct sockaddr *)&a, len) || listen(l, 16)) _exit(1);
                if (write(up[1], "1", 1) != 1) _exit(1);
                if (getenv("ZOMBIE")) {  /* exits after the fold, not reaped */
                    char d;
                    _exit(read(die[0], &d, 1) < 0);
                }
                for (;;) {
                    int s = accept(l, NULL, NULL);
                    if (s < 0) continue;
                    char buf[256]; int fd;
                    if (msg_recv(s, buf, sizeof(buf), &fd) == 0) {
                        int ids = !strncmp(buf, "ids ", 4);
                        if (ids && write(cnt[1], "i", 1) != 1) _exit(1);
                        msg_send(s, ids ? getenv("IDS_REPLY") : maps_reply, -1);
                    }
                    close(s);
                }
            }
            close(up[1]);
            char b;
            if (read(up[0], &b, 1) != 1) return 4;
            kids[f] = k;
        }
#ifdef XANY_ASK_SECS
        if (getenv("ASK_SECS")) xany_ask_secs = atof(getenv("ASK_SECS"));
#endif
        close(cnt[1]);
        pthread_mutex_lock(&mu);
        probe_oom = getenv("OOM") ? atoi(getenv("OOM")) : 0;
        for (int f = 0; f < nf && f < 8; f++) {
            char st; unsigned long long ks = 0;
            proc_start(kids[f], &st, &ks);
            for (int i = 0; i < nrec && i <= XPEER_MAX; i++)
                xpeer_put(clean ? live_ids[i] : 1001 + (unsigned long long)i, kids[f], reused ? ks + 1 : ks);
            if (getenv("REFOLD"))
                for (int i = 0; i <= XPEER_MAX; i++) xpeer_put(20001 + (unsigned long long)i, kids[f], ks);
            if (reused && strcmp(getenv("REUSED"), "2")) xpeer_put(5000, kids[f], ks);
        }
        probe_oom = 0;
        pthread_mutex_unlock(&mu);
        if (!strcmp(unmap, "after") && w_unmap(0x10000000, SZ)) return 3;
        pthread_mutex_lock(&mu);
        if (getenv("ZOMBIE")) {
            close(die[0]);
            close(die[1]);  /* each one exits */
            for (int f = 0; f < nf && f < 8; f++)
                for (int t = 0; t < 500; t++) {
                    char st = 0; unsigned long long ks;
                    if (proc_start(kids[f], &st, &ks) == 0 && st == 'Z') break;
                    usleep(10000);
                }
        }
#ifdef XANY_ASK_SECS
        printf("lost=%d\n", xanys_lost);
#endif
        printf("folded=%d recorded=%d\n", n_xanys, n_xpeers);
        pthread_mutex_unlock(&mu);
        if (getenv("PROC_FAIL")) { probe_proc_fail = kids[0]; probe_proc_fail_n = atoi(getenv("PROC_FAIL")); }
        char rep[512];
        double t0 = secs();
        do_quiesce(rep, sizeof(rep));
        printf("secs=%.0f\nquiesce=%s\n", secs() - t0, rep[0] ? rep : "ok");
        gate_open();
        for (int f = 0; f < nf && f < 8; f++) { kill(kids[f], SIGKILL); waitpid(kids[f], NULL, 0); }
        int asked = 0;
        for (char d; read(cnt[0], &d, 1) == 1;) asked++;  /* every writer is gone */
        printf("ids_asked=%d\n", asked);
        return 0;
    }
    if (!strcmp(c, "ids_many")) {
        /* The importer (a real shim) still maps NIMP of our ids; with
         * $ALIAS, NIMP live imports of one id (aliases of one allocation);
         * ALIAS=2: of two ids, interleaved (not next to each other). */
        int nimp = getenv("NIMP") ? atoi(getenv("NIMP")) : 2000, alias = getenv("ALIAS") ? atoi(getenv("ALIAS")) : 0;
        start_ctl();
        int up[2], down[2];
        pid_t parent = getpid();
        if (pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]); close(down[1]);
            if (prctl(PR_SET_PDEATHSIG, SIGKILL) || getppid() != parent) _exit(1);
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = n_vallocs = 0;
            for (int i = 0; i < nimp; i++) {
                PUSH(imps, ((struct imp){ .app_h = 999 + i, .cur_h = 999 + i, .peer = getppid(),
                                          .key = 10000000000000000000ULL + (alias ? i % alias : i) }));
                PUSH(maps, ((struct map){ .va = 0x50000000 + (CUdeviceptr)i * SZ, .size = SZ, .imp = i, .nacc = 1,
                                          .acc = { rw_on(0) } }));
            }
            pthread_mutex_unlock(&mu);
            char b;
            if (write(up[1], "1", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        close(up[1]); close(down[0]);
        char b;
        if (read(up[0], &b, 1) != 1) return 4;
        char st; unsigned long long ks = 0;
        proc_start(k, &st, &ks);
        pthread_mutex_lock(&mu);
        for (int i = 0; i <= XPEER_MAX; i++) xpeer_put(1001 + i, k, ks);
        pthread_mutex_unlock(&mu);
        char rep[512];
        do_quiesce(rep, sizeof(rep));
        /* Which of its ids are recorded again (its reply, all of them). */
        int again = 0;
        for (int i = 0; i < nimp; i++) {
            int has = 0;
            for (int j = 0; !has && j < n_xpeers; j++)
                has = xpeers[j].pid == k && xpeers[j].id == 10000000000000000000ULL + i;
            again += has;
        }
        printf("quiesce=%s\nrecorded_again=%d\n", rep[0] ? rep : "ok", again);
        gate_open();
        if (write(down[1], "x", 1) != 1) return 5;
        waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "load_guard")) {
        /* Review of c594ca055: whether this process was restored and not
         * loaded cannot be told: its start time was unreadable when the
         * control thread recorded it (0), or is now. */
        start_ctl();
        const char *why = getenv("WHY");
        char rep[512];
        if (!strcmp(why, "recorded") || !strcmp(why, "recovered")) {
            /* As start_ctl leaves it when its read fails. */
            __atomic_store_n(&self_start, 0, __ATOMIC_SEQ_CST);
            __atomic_store_n(&self_start_unread, 1, __ATOMIC_SEQ_CST);
        } else probe_proc_fail = getpid(), probe_proc_fail_n = 1;
        if (!strcmp(why, "recovered")) {
            /* CodeRabbit (c3bbe6bbe): a later "load" whose read works
             * installs the baseline; the records' start times are still
             * made unknown (no baseline: it may be a restore). */
            pthread_mutex_lock(&mu);
            xpeer_put(7001, 4242, 100);
            pthread_mutex_unlock(&mu);
            do_load(rep, sizeof(rep), NULL);
            printf("load=%s\nxpeer_start=%llu\n", rep[0] ? "done" : "none", n_xpeers ? xpeers[0].start : 99ULL);
            n_xpeers = 0;  /* a made-up peer: not for the quiesce below */
        }
        do_quiesce(rep, sizeof(rep));
        for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
        printf("quiesce=%s\n", rep[0] ? rep : "ok");
        gate_open();
        return 0;
    }
    if (!strcmp(c, "xpeer_starts")) {
        /* One id recorded for one pid with two known start times (the
         * second process at a reused pid), then unknown, then known. */
        pthread_mutex_lock(&mu);
        xpeer_put(7001, 4242, 100);
        xpeer_put(7001, 4242, 200);
        int two = n_xpeers;
        xpeer_put(7001, 4242, 0);
        int unk = n_xpeers;
        printf("two_starts=%d", two);
        for (int i = 0; i < n_xpeers; i++) printf(" start%d=%llu", i, xpeers[i].start);
        printf(" after_unknown=%d\n", unk);
        pthread_mutex_unlock(&mu);
        return 0;
    }
    if (!strcmp(c, "fold_reused")) {
        /* An importer whose records were folded exited and was reaped; its
         * pid is now another live process's (here the test runner's, which
         * has no control socket). Its start time: the exited one's. */
        char st;
        unsigned long long was = 0;
        pid_t gone = fork();
        if (gone < 0) return 3;
        if (!gone) { pause(); _exit(0); }
        if (proc_start(gone, &st, &was) != 0 || !was) return 4;
        kill(gone, SIGKILL);
        waitpid(gone, NULL, 0);
        pthread_mutex_lock(&mu);
        for (int i = 0; i <= XPEER_MAX; i++) xpeer_put(1000 + i, getppid(), was);
        printf("folded=%d dirty=%d\n", n_xanys, n_xanys ? xanys[0].dirty : -1);
        pthread_mutex_unlock(&mu);
        char rep[512];
        do_quiesce(rep, sizeof(rep));
        printf("quiesce=%s\n", rep[0] ? rep : "ok");
        gate_open();
        return 0;
    }
    if (!strcmp(c, "xpeer_churn")) {
        /* Pass 15 (P2): one long-lived importer opens and closes 4,097
         * of this process's exports, which this process then frees. The
         * importer records (id, pid) filled at 4,096 and the next was
         * lost for good: every later "quiesce" refused, though the
         * importer maps none of them. CHURN_KEEP=N: the importer still
         * maps the Nth (0-based), which quiesce must refuse: one folded
         * at the overflow (5), or the one recorded after it (4096). */
        int nid = 4097, keep = getenv("CHURN_KEEP") ? atoi(getenv("CHURN_KEEP")) : -1;
        unsigned long long *ids = calloc(nid, sizeof(*ids));
        pthread_mutex_lock(&mu);
        for (int i = 0; i < nid; i++) ids[i] = xreg_id(0x100000000ULL + (CUdeviceptr)i * SZ, 0);
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2], down[2];
        if (!ids || pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]); close(down[1]);
            prctl(PR_SET_PDEATHSIG, SIGKILL);
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = n_vallocs = 0;
            if (keep >= 0 && keep < nid) {
                PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = ids[keep],
                                          .app_released = 1 }));
                PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0, .nacc = 1, .acc = { rw_on(0) } }));
            }
            pthread_mutex_unlock(&mu);
            int ok = 0;
            for (int i = 0; i < nid; i++) {
                char rq[64], r2[64] = "";
                snprintf(rq, sizeof(rq), "live %llu", ids[i]);
                ok += request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            }
            char b;
            if (write(up[1], ok == nid ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            _exit(0);
        }
        close(up[1]); close(down[0]);
        char b = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        pthread_mutex_lock(&mu);
        while (n_xregs) xreg_del(n_xregs - 1);  /* this process frees them all */
        pthread_mutex_unlock(&mu);
        char rep[512];
        do_quiesce(rep, sizeof(rep));
        for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
        printf("asked=%c quiesce1=%s\n", b, rep[0] ? rep : "ok");
        gate_open();
        do_quiesce(rep, sizeof(rep));  /* recomputed, never latched */
        for (char *q = rep; *q; q++) if (*q == ' ') *q = '_';
        printf("quiesce2=%s\n", rep[0] ? rep : "ok");
        gate_open();
        if (write(down[1], "x", 1) != 1) return 5;
        waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "rev_restart_start") || !strcmp(c, "rev_restart_ctl")) {
        /* Review of #3996: an importer resolved our fd export (id 1) and still maps
         * it. A CRIU restore keeps every pid but changes what
         * /proc/PID/stat reports as the start time. rev_restart_start
         * simulates that by shifting the recorded start; the importer then
         * asks "live" again (as remap/quiesce do after a restore), which
         * must refresh it. Then this process frees the export: quiesce
         * must refuse (the peer maps it). rev_restart_ctl: no shift. */
        int shift = !strcmp(c, "rev_restart_start");
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        unsigned long long id = xreg_id(0x10000000, 0);
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2], down[2];
        if (pipe(up) || pipe(down)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]); close(down[1]);
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = 0;
            PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = id, .app_released = 1 }));
            PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0 }));
            pthread_mutex_unlock(&mu);
            char rq[64], r2[64] = "", b;
            snprintf(rq, sizeof(rq), "live %llu", id);
            int ok = request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            if (write(up[1], ok ? "1" : "0", 1) != 1 || read(down[0], &b, 1) != 1) _exit(1);
            r2[0] = 0;  /* after the "restore": asked again */
            ok = request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            if (write(up[1], ok ? "1" : "0", 1) != 1) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]); close(down[0]);
        char b = 0, b2 = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        pthread_mutex_lock(&mu);
        unsigned long long before = n_xpeers ? xpeers[0].start : 0;
        if (shift && n_xpeers) xpeers[0].start += 4242;  /* what /proc reports after a restore */
        pthread_mutex_unlock(&mu);
        if (write(down[1], "x", 1) != 1 || read(up[0], &b2, 1) != 1) return 4;
        pthread_mutex_lock(&mu);
        int refreshed = 0;  /* a record with the start time read when it asked again */
        for (int i = 0; i < n_xpeers; i++) refreshed |= xpeers[i].start == before;
        pthread_mutex_unlock(&mu);
        printf("resolved=%c%c recorded=%d refreshed=%d\n", b, b2, n_xpeers, refreshed);
        if (w_unmap(0x10000000, SZ) || w_release(h)) return 3;  /* freed under the peer's import */
        quiesce();
        gate_open();
        printf("xpeers_left=%d\n", n_xpeers);
        kill(k, SIGKILL); waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "rev_foreign_listener")) {
        /* Review of #3996: a control socket whose name carries the pid of a live
         * process that is not the listener (what a shim in another pid
         * namespace looks like on a shared network namespace: hostNetwork,
         * or a second container in the pod). On the fabric path, a remote
         * fabric import must still quiesce. */
        int up[2];
        if (pipe(up)) return 3;
        pid_t sl = fork();
        if (sl < 0) return 3;
        if (!sl) { close(up[0]); close(up[1]); execlp("sleep", "sleep", "30", (char *)NULL); _exit(1); }
        pid_t k = fork();
        if (k < 0) { kill(sl, SIGKILL); waitpid(sl, NULL, 0); return 3; }
        if (!k) {
            close(up[0]);
            struct sockaddr_un a;
            socklen_t len = sock_addr(sl, &a);
            int l = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
            if (l < 0 || bind(l, (struct sockaddr *)&a, len) || listen(l, 16)) _exit(1);
            if (write(up[1], "1", 1) != 1) _exit(1);
            for (;;) { int s = accept(l, NULL, NULL); if (s >= 0) { char buf[256]; int fd; msg_recv(s, buf, sizeof(buf), &fd); msg_send(s, "err busy", -1); close(s); } }
        }
        /* "err busy" (CodeRabbit): read, it would make the import unsure
         * and refuse; the peer check must keep it from being read. */
        close(up[1]);
        char b;
        if (read(up[0], &b, 1) != 1) {
            kill(k, SIGKILL); waitpid(k, NULL, 0);
            kill(sl, SIGKILL); waitpid(sl, NULL, 0);
            return 4;
        }
        CUmemFabricHandle fh;
        memset(&fh, 0x7e, sizeof(fh));
        CUmemGenericAllocationHandle ih = 0;
        /* Both children are reaped on every path (CodeRabbit): a setup
         * failure reports, instead of leaving the listener running. */
        int rc = 0;
        if (w_import(&ih, &fh, CU_MEM_HANDLE_TYPE_FABRIC) || w_map(0x50000000, SZ, 0, ih, 0)) {
            printf("setup_failed=import\n");
            rc = 3;
        } else {
            printf("peer=%d unsure=%d\n", n_imps ? imps[0].peer : -1, n_imps ? imps[0].unsure : -1);
            quiesce();
            gate_open();
        }
        kill(k, SIGKILL); waitpid(k, NULL, 0);
        kill(sl, SIGKILL); waitpid(sl, NULL, 0);
        return rc;
    }
    if (!strcmp(c, "rev_dead_record")) {
        /* Review of #3996: this process frees its fabric export (id 1) first; a
         * peer then resolves the handle ("whosefab": the fexps entry keeps
         * the id) and maps it. The record is made with dead = 0 and is
         * never asked. */
        CUmemFabricHandle fh;
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_FABRIC, 0x10000000);
        if (w_export(&fh, h, CU_MEM_HANDLE_TYPE_FABRIC, 0)) return 3;
        start_ctl();
        if (w_unmap(0x10000000, SZ) || w_release(h)) return 3;
        int up[2];
        if (pipe(up)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]);
            start_ctl();
            char rq[16 + 2 * sizeof(fh.data)] = "whosefab ", r2[64] = "";
            hex_encode(fh.data, sizeof(fh.data), rq + 9);
            int ok = request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strncmp(r2, "ok ", 3);
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = 0;
            PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = ok ? strtoull(r2 + 3, NULL, 10) : 0, .fab = 1 }));
            PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0 }));
            pthread_mutex_unlock(&mu);
            if (write(up[1], ok ? "1" : "0", 1) != 1) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]);
        char b;
        if (read(up[0], &b, 1) != 1) return 4;
        printf("resolved=%c recorded=%d dead=%d\n", b, n_xpeers, n_xpeers ? xpeers[0].dead : -1);
        quiesce();
        gate_open();
        kill(k, SIGKILL); waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "restart_load")) {
        /* Review of #3996 (P1): a restore keeps pids but changes their
         * start time. A peer recorded before it, which still maps the
         * export, does not ask again; "load" (which every restore runs)
         * must make the recorded start unknown, so quiesce asks it. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        unsigned long long id = xreg_id(0x10000000, 0);
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2];
        if (pipe(up)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]);
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = 0;
            PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = id, .app_released = 1 }));
            PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0 }));
            pthread_mutex_unlock(&mu);
            char rq[64], r2[64] = "";
            snprintf(rq, sizeof(rq), "live %llu", id);
            int ok = request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            if (write(up[1], ok ? "1" : "0", 1) != 1) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]);
        char b = 0, rep[512];
        if (read(up[0], &b, 1) != 1) return 4;
        pthread_mutex_lock(&mu);
        if (n_xpeers) xpeers[0].start += 4242;  /* what /proc reports after a restore */
        self_start += 4242;  /* this process's own start time, before the restore */
        pthread_mutex_unlock(&mu);
        do_load(rep, sizeof(rep), NULL);
        printf("resolved=%c recorded=%d start_after_load=%llu\n", b, n_xpeers, n_xpeers ? xpeers[0].start : 1ULL);
        if (w_unmap(0x10000000, SZ) || w_release(h)) return 3;
        quiesce();
        gate_open();
        kill(k, SIGKILL); waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "rollback_load")) {
        /* CodeRabbit: an in-place rollback "load" (no restore: this
         * process's start time is unchanged) keeps the recorded start
         * times, so a recorded importer whose pid a live, unrelated
         * process has taken since is still cleared unasked. */
        start_ctl();
        int up[2];
        if (pipe(up)) return 3;
        pid_t sl = fork();
        if (sl < 0) return 3;
        if (!sl) { close(up[0]); if (write(up[1], "1", 1) != 1) _exit(1); pause(); _exit(0); }
        close(up[1]);
        char b, st = 0, rep[512];
        unsigned long long real = 0;
        if (read(up[0], &b, 1) != 1 || proc_start(sl, &st, &real) != 0 || !real) {
            kill(sl, SIGKILL); waitpid(sl, NULL, 0);
            return 4;
        }
        pthread_mutex_lock(&mu);
        PUSH(xpeers, ((struct xpeer){ 1, sl, 1, real + 1 }));
        pthread_mutex_unlock(&mu);
        do_load(rep, sizeof(rep), NULL);
        printf("start_kept=%d\n", n_xpeers && xpeers[0].start == real + 1);
        quiesce();
        gate_open();
        printf("xpeers_left=%d alive=%d\n", n_xpeers, kill(sl, 0) == 0);
        kill(sl, SIGKILL); waitpid(sl, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "recycled_pid")) {
        /* A recorded importer's pid now names another process (another
         * start time): it maps nothing of ours, and is not asked. */
        int up[2];
        if (pipe(up)) return 3;
        pid_t sl = fork();
        if (sl < 0) return 3;
        if (!sl) {  /* alive through quiesce (CodeRabbit): it says so, then waits */
            close(up[0]);
            if (write(up[1], "1", 1) != 1) _exit(1);
            pause();
            _exit(0);
        }
        close(up[1]);
        char b, st = 0;
        unsigned long long real = 0;
        if (read(up[0], &b, 1) != 1 || proc_start(sl, &st, &real) != 0 || !real) {
            kill(sl, SIGKILL); waitpid(sl, NULL, 0);
            return 4;
        }
        pthread_mutex_lock(&mu);
        PUSH(xpeers, ((struct xpeer){ 1, sl, 1, real + 1 }));  /* recorded for an earlier process with this pid */
        pthread_mutex_unlock(&mu);
        quiesce();
        gate_open();
        printf("xpeers_left=%d alive=%d state=%c\n", n_xpeers, kill(sl, 0) == 0, st);
        kill(sl, SIGKILL); waitpid(sl, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "leader_exited")) {
        /* A recorded importer whose main thread exited while its other
         * threads (the control thread among them) run on: /proc shows
         * the leader as a zombie, but the process maps our export. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        unsigned long long id = xreg_id(0x10000000, 0);
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2];
        if (pipe(up)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]);
            start_ctl();
            pthread_mutex_lock(&mu);
            n_imps = n_maps = n_lmaps = n_xregs = 0;
            PUSH(imps, ((struct imp){ .app_h = 999, .cur_h = 999, .peer = getppid(), .key = id, .app_released = 1 }));
            PUSH(maps, ((struct map){ .va = 0x50000000, .size = SZ, .imp = 0 }));
            pthread_mutex_unlock(&mu);
            char rq[64], r2[64] = "";
            snprintf(rq, sizeof(rq), "live %llu", id);
            int ok = request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            if (write(up[1], ok ? "1" : "0", 1) != 1) _exit(1);
            pthread_exit(NULL);  /* the control thread serves on */
        }
        close(up[1]);
        char b = 0, st = 0;
        if (read(up[0], &b, 1) != 1) return 4;
        char path[64];
        snprintf(path, sizeof(path), "/proc/%d/stat", (int)k);
        for (int i = 0; i < 1000 && st != 'Z'; i++) {
            FILE *f = fopen(path, "r");
            char line[512] = "";
            if (f) { if (!fgets(line, sizeof(line), f)) line[0] = 0; fclose(f); }
            char *q = strrchr(line, ')');
            st = q && q[1] ? q[2] : 0;
            if (st != 'Z') usleep(10000);
        }
        printf("leader_zombie=%d\n", st == 'Z');
        if (w_unmap(0x10000000, SZ) || w_release(h)) return 3;
        quiesce();
        gate_open();
        kill(k, SIGKILL); waitpid(k, NULL, 0);
        return 0;
    }
    if (!strcmp(c, "xpeers_full")) {
        /* More records than the table holds: they are folded into one per
         * process, which quiesce asks ("ids"). The process here (the test
         * runner) is live and answers nothing, so it may map them: refused. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        (void)h;
#ifdef XPEER_MAX
        /* Records of a live process (the test runner) whose start time is
         * unknown: none can be pruned. */
        pthread_mutex_lock(&mu);
        for (int i = 0; i <= XPEER_MAX; i++) xpeer_put(1000 + i, getppid(), 0);
        pthread_mutex_unlock(&mu);
#endif
        printf("recorded=%d folded=%d\n", n_xpeers, n_xanys);
        quiesce();
        gate_open();
        return 0;
    }
    if (!strcmp(c, "xpeers_full_stale") || !strcmp(c, "xpeers_full_restored")) {
        /* Review of #3996 (P3): a full table of records whose processes
         * are gone ("stale": a pid that exited and was reaped) is pruned
         * before anything is folded. "restored": a live process whose start
         * time differs, as every one does after a restore before "load":
         * never pruned (a start time is compared only at quiesce), so its
         * records are folded, not dropped. */
        int restored = !strcmp(c, "xpeers_full_restored");
        char st;
        unsigned long long real = 0;
        if (proc_start(getppid(), &st, &real) != 0 || !real) return 4;
        pid_t gone = fork();
        if (gone < 0) return 3;
        if (!gone) _exit(0);
        waitpid(gone, NULL, 0);
        alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        unsigned long long id = xreg_id(0x10000000, 0);
        for (int i = 0; i < XPEER_MAX; i++) xpeer_put(1000 + i, restored ? getppid() : gone, restored ? real + 1 : 0);
        int full = n_xpeers;
        xpeer_put(id, getppid(), real);
        printf("full=%d recorded=%d folded=%d\n", full, n_xpeers, n_xanys);
        pthread_mutex_unlock(&mu);
        if (restored) {  /* restored, and "load" has not run: this process's start time differs too */
            unsigned long long me = 0;
            if (proc_start(getpid(), &st, &me) != 0 || !me) return 4;
            __atomic_store_n(&self_start, me + 1, __ATOMIC_SEQ_CST);
        }
        quiesce();
        gate_open();
        return 0;
    }
    if (!strcmp(c, "vallocretain") || !strcmp(c, "vallocretain_paired")) {
        /* CodeRabbit (#3996): the app retains the handle of a cuMemAlloc
         * the shim backs (a valloc) and exported by CUDA IPC. "release"
         * drops the shim's reference and "load" gives the va new memory;
         * the retained handle would still name the old. _paired: the app
         * releases the retain again (NCCL's check), which changes nothing. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000), t = 0;
        pthread_mutex_lock(&mu);
        PUSH(vallocs, ((struct valloc){ 0x10000000, SZ, h, 0, 0, NULL, NULL }));
        n_lmaps = 0;
        (void)xreg_id(0x10000000, h);  /* cuIpcGetMemHandle's id */
        pthread_mutex_unlock(&mu);
        if (w_retain(&t, (void *)0x10000000)) exit(3);
        if (!strcmp(c, "vallocretain_paired") && w_release(t)) exit(3);
        quiesce();
        gate_open();
        return 0;
    }
    if (!strcmp(c, "free_after_quiesce")) {
        /* Review of #3996 (P2): after quiesce, the app frees an allocation
         * it exported by CUDA IPC while an importer still maps it. The
         * free must wait in the memory gate, as an unmap does, until the
         * checkpoint is over: the importer's bytes would be lost. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        PUSH(vallocs, ((struct valloc){ 0x10000000, SZ, h, 0, 0, NULL, NULL }));
        n_lmaps = 0;
        unsigned long long id = xreg_id(0x10000000, h);  /* cuIpcGetMemHandle's id */
        pthread_mutex_unlock(&mu);
        (void)id;
        quiesce();
        pthread_t t;
        free_va = 0x10000000;
        pthread_create(&t, NULL, freer, NULL);
        /* Seen waiting in the memory gate, or returned (CodeRabbit): a
         * slow thread is never taken for a gate. */
        int during = 0, waited = 0;
        for (int i = 0; i < 10000 && !during && !waited; i++) {
            usleep(1000);
            during = __atomic_load_n(&free_done, __ATOMIC_SEQ_CST);
            pthread_mutex_lock(&gate_mu);
            waited = mgate.waiting > 0;
            pthread_mutex_unlock(&gate_mu);
        }
        pthread_mutex_lock(&mu);
        int kept = n_xregs;
        pthread_mutex_unlock(&mu);
        gate_open();
        pthread_join(t, NULL);
        printf("freed_while_quiesced=%d waited=%d id_kept=%d freed_after=%d free_r=%d\n", during, waited, kept,
               __atomic_load_n(&free_done, __ATOMIC_SEQ_CST), free_r);
        return 0;
    }
    if (!strcmp(c, "rev_silent_importer")) {
        /* Review of #3996: a recorded importer that is alive and maps our freed
         * export, but no longer answers (its control socket is gone).
         * Quiesce must refuse (busy), never clear the record. */
        CUmemGenericAllocationHandle h = alloc(CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0x10000000);
        pthread_mutex_lock(&mu);
        unsigned long long id = xreg_id(0x10000000, 0);
        pthread_mutex_unlock(&mu);
        start_ctl();
        int up[2];
        if (pipe(up)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(up[0]);
            start_ctl();
            char rq[64], r2[64] = "";
            snprintf(rq, sizeof(rq), "live %llu", id);
            int ok = request(getppid(), rq, -1, r2, sizeof(r2), NULL) == 0 && !strcmp(r2, "ok");
            close(listen_fd);  /* silent from now on */
            if (write(up[1], ok ? "1" : "0", 1) != 1) _exit(1);
            sleep(60);
            _exit(0);
        }
        close(up[1]);
        char b;
        if (read(up[0], &b, 1) != 1) return 4;
        if (w_unmap(0x10000000, SZ) || w_release(h)) return 3;
        printf("resolved=%c recorded=%d\n", b, n_xpeers);
        quiesce();
        gate_open();
        printf("xpeers_left=%d\n", n_xpeers);
        kill(k, SIGKILL); waitpid(k, NULL, 0);
        return 0;
    }
    return 2;
}
"""


class FabricVisible(unittest.TestCase):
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

    def probe(self, case, fabric=None, noaccess=False, stub_env=None):
        env = {k: v for k, v in os.environ.items() if k not in ("NVSNAP_GPUSHARE_FABRIC", "STUB_NOACCESS")
               and not k.startswith("STUB_")}
        if fabric is not None:
            env["NVSNAP_GPUSHARE_FABRIC"] = fabric
        if noaccess:
            env["STUB_NOACCESS"] = "1"
        env.update(stub_env or {})
        p = subprocess.run([os.path.join(self.tmp, "probe"), case], capture_output=True, text=True, timeout=60,
                           env=env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = {}
        for line in p.stdout.splitlines():
            key = line.split("=", 1)[0]
            if key in ("quiesce", "release", "load"):
                out[key] = line[len(key) + 1:]
                out.setdefault(key + "s", []).append(out[key])
                continue
            out.update(kv.split("=", 1) for kv in line.split() if "=" in kv)
        out["log"] = p.stderr
        return out

    def test_attribute_reads_as_the_driver_reports(self):
        # Linked directly, through dlsym and through cuGetProcAddress (the
        # shim's hook table): a hook there would hide it from apps that
        # look it up (CodeRabbit).
        for fabric in (None, "0", "1"):
            out = self.probe("attr", fabric)
            self.assertEqual((out["attr"], out["r"]), ("1", "0"), "NVSNAP_GPUSHARE_FABRIC=%s: %s" % (fabric, out))
            self.assertEqual((out["dlsym"], out["gpa"], out["hooked"]), ("1", "1", "0"), out)
        self.assertNotIn("hiding fabric", out["log"])

    def test_fabric_allocation_reaches_the_driver_and_quiesces(self):
        for fabric in (None, "1"):
            out = self.probe("fabric", fabric)
            self.assertEqual(out["create"], "0", "the fabric cuMemCreate must reach the driver: %s" % out)
            self.assertTrue(int(out["types"], 16) & 0x8, out)  # CU_MEM_HANDLE_TYPE_FABRIC
            self.assertEqual(out["quiesce"], "ok quiesced", out)
            self.assertEqual((out["untouched"], out["unmaps"], out["releases"]), ("1", "0", "0"), out)

    def test_fabric_multicast_reaches_the_driver_and_quiesces(self):
        for fabric in (None, "1"):
            out = self.probe("mc", fabric)
            self.assertEqual(out["create"], "0", out)
            self.assertTrue(int(out["types"], 16) & 0x8, out)
            self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_remote_fabric_import_refused_off_the_fabric_path(self):
        out = self.probe("import")
        q = out["quiesce"]
        self.assertEqual(out["import"], "0", out)
        self.assertTrue(q.startswith("err fabric handle import of handle "), out)
        self.assertIn("no exporter on this node", q)
        self.assertIn("NVSNAP_GPUSHARE_FABRIC=1", q)
        self.assertEqual(out["gates_closed"], "0", "a refused quiesce must let the app run on")
        self.assertEqual((out["untouched"], out["unmaps"], out["releases"], out["creates"]), ("1", "0", "0", "1"), out)

    def test_remote_fabric_import_quiesces_on_the_fabric_path(self):
        self.assertEqual(self.probe("import", "1")["quiesce"], "ok quiesced")

    def test_aliased_fabric_export_refused_at_quiesce(self):
        for fabric in (None, "1"):
            out = self.probe("alias", fabric)
            q = out["quiesce"]
            self.assertEqual(out["export"], "0", out)
            self.assertEqual(out["replace"], "801", "load cannot replace it (NOT_SUPPORTED): %s" % out)
            self.assertTrue(q.startswith("err fabric handle export of allocation "), out)
            self.assertIn("mapped at 2 addresses", q)
            self.assertNotIn("busy", q)
            self.assertEqual(out["gates_closed"], "0", "a refused quiesce must let the app run on")
            self.assertEqual((out["untouched"], out["unmaps"], out["releases"], out["creates"]),
                             ("1", "0", "0", "1"), out)

    def test_unsaved_host_fabric_export_refused_at_quiesce(self):
        for fabric in (None, "1"):
            out = self.probe("hostnuma", fabric, noaccess=True)
            q = out["quiesce"]
            self.assertEqual(out["export"], "0", out)
            self.assertEqual(out["replace"], "801", "load cannot replace it (NOT_SUPPORTED): %s" % out)
            self.assertTrue(q.startswith("err fabric handle export of allocation "), out)
            self.assertIn("not device memory", q)
            self.assertEqual(out["gates_closed"], "0", "a refused quiesce must let the app run on")
            self.assertEqual((out["untouched"], out["unmaps"], out["releases"], out["creates"]),
                             ("1", "0", "0", "1"), out)

    def test_fabric_export_no_gpu_can_access_refused_at_quiesce(self):
        for fabric in (None, "1"):
            out = self.probe("export", fabric, noaccess=True)
            q = out["quiesce"]
            self.assertTrue(q.startswith("err fabric handle export of allocation "), out)
            self.assertIn("no GPU has access to it", q)
            self.assertEqual(out["gates_closed"], "0", "a refused quiesce must let the app run on")
            self.assertEqual((out["untouched"], out["unmaps"], out["releases"]), ("1", "0", "0"), out)

    def held_in_gate(self, out):
        # The late change runs on an app thread. Where a memory gate holds
        # it until the gates open, it never reaches the driver before
        # "release", which then has nothing to refuse.
        if out["late_done"] == "1":
            return False
        self.assertTrue(out["release"].startswith("ok"), "the held change must not be seen by release: %s" % out)
        return True

    def test_alias_mapped_after_quiesce_refused_at_release_and_rolls_back(self):
        out = self.probe("late_alias")
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        if self.held_in_gate(out):
            return
        r = out["release"]
        self.assertTrue(r.startswith("err fabric handle export of allocation "), out)
        self.assertIn("mapped at 2 addresses", r)
        self.assertEqual((out["untouched"], out["unmaps"], out["releases"]), ("1", "0", "0"),
                         "a refused release must change nothing: %s" % out)
        self.assertTrue(out["load"].startswith("ok loaded"), "the rollback's load must succeed: %s" % out)

    def test_two_exports_late_alias_rollback_allocates_nothing(self):
        # The GPU has room for the app's two allocations and no more: a
        # rollback after a release that dropped nothing must not allocate.
        out = self.probe("two_late_alias", stub_env={"STUB_MAX_CREATES": "2"})
        self.assertEqual((out["export"], out["export2"], out["quiesce"]), ("0", "0", "ok quiesced"), out)
        if out["late_done"] == "0":  # held in a memory gate: release saw no alias
            self.assertNotIn("mapped at 2 addresses", out["release"], out)
            return
        r = out["release"]
        self.assertTrue(r.startswith("err fabric handle export of allocation 0x10000000 "), out)
        self.assertIn("mapped at 2 addresses", r)
        self.assertEqual(out["second_untouched"], "1", out)
        self.assertTrue(out["load"].startswith("ok loaded 0 allocation(s)"),
                        "the rollback's load must not replace what release never dropped: %s" % out)
        self.assertEqual((out["creates"], out["h1"], out["h2"], out["contents"]), ("2", "1", "2", "1"), out)

    def test_partial_release_rollback_replaces_only_what_was_dropped(self):
        # Release saves and frees the first export, then fails on the
        # second: the rollback re-creates the first (one allocation, room
        # for which the free left) and leaves the second as it is.
        out = self.probe("two_partial", stub_env={"STUB_MAX_CREATES": "3", "STUB_DTOH_FAIL": "30000000"})
        self.assertEqual((out["export"], out["export2"], out["quiesce"]), ("0", "0", "ok quiesced"), out)
        self.assertTrue(out["release"].startswith("err release: save app allocation: "), out)
        self.assertEqual(out["second_untouched"], "1", out)
        self.assertTrue(out["load"].startswith("ok loaded 1 allocation(s)"),
                        "the rollback's load must re-create only the dropped allocation: %s" % out)
        self.assertEqual((out["creates"], out["h1"], out["h2"], out["contents"]), ("3", "3", "2", "1"), out)
        self.assertEqual(out["first_republished"], "1", out)

    def test_rollback_with_nothing_dropped_publishes_the_current_fabric_key(self):
        for case in ("retry_save", "retry_busy"):
            with self.subTest(case=case):
                env = {"STUB_MAX_CREATES": "2", "STUB_MAP_PATH": os.path.join(self.tmp, case)}
                out = self.probe(case, fabric="1", stub_env=env)
                self.assertEqual((out["import0"], out["changed"], out["creates"]), ("1", "1", "2"), out)
                self.assertEqual(out["posix"], "1", out)
                self.assertEqual(out["import1"], "1", out)

    def test_exporter_mapping_moved_refuses_untouched(self):
        # Hostile app: it imports its own fabric export, then moves the
        # exporter's mapping (unmaps it and maps it elsewhere, maps it
        # elsewhere first, or holds a temporary reference while it does).
        # An id names an allocation and is never moved (invariant 9); what
        # the shim's records cannot prove it can give back at "load" is
        # refused: quiesce refuses, named, and the app runs on untouched
        # (invariant 5). Before, the ninth pass moved the id and restored,
        # and the tenth pass found states that tracking missed.
        for case in ("moved", "moved_mapfirst", "tempref", "relretain", "unmapped"):
            out = self.probe(case)
            self.assertEqual((out["export"], out["import"]), ("0", "0"), out)
            self.assertTrue(out["quiesce"].startswith(
                "err shared allocation (id 1) was unmapped while still referenced"), "%s: %s" % (case, out))
            self.assertEqual(out["gates_closed"], "0", "%s: %s" % (case, out))

    def test_changed_export_is_not_reported_gone(self):
        # An importer's rollback "load" takes "err gone" as success and
        # leaves its mapping down. An export that was unmapped while still
        # referenced is not gone: it cannot be given back, so the importer's
        # load must fail and the rollback must not report success.
        out = self.probe("unmapped")
        self.assertTrue(out["quiesce"].startswith("err shared allocation (id 1) was unmapped"), out)
        self.assertEqual(out["refetch_gone"], "0",
                         "a changed export was reported gone: a rollback would leave its import unmapped: %s" % out)
        self.assertEqual(out["refetch_export_err"], "1", out)

    def test_changed_export_nobody_asked_for_quiesces(self):
        # Review (P2): an fd export the app unmapped but still holds, which
        # no process ever resolved, refused every quiesce for as long as
        # the app held it. The driver's checkpoint keeps the memory.
        out = self.probe("changed_alone")
        self.assertEqual(out["changed"], "1", out)
        self.assertEqual((out["quiesce"], out["gates_closed"]), ("ok quiesced", "1"), out)

    def test_changed_export_a_peer_no_longer_maps_quiesces(self):
        out = self.probe("changed_peer_no")
        self.assertEqual((out["resolved"], out["changed"]), ("1", "1"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual(out["xpeers_left"], "0", out)

    def test_changed_export_a_peer_still_maps_refuses(self):
        out = self.probe("changed_peer")
        self.assertEqual((out["resolved"], out["changed"]), ("1", "1"), out)
        self.assertEqual(out["quiesce"], "err shared allocation (id 1) was unmapped while still referenced and pid %s "
                         "still maps it: it cannot be exported to it again (cold start)" % out["peer"], out)
        self.assertEqual(out["gates_closed"], "0", out)

    def test_changed_fabric_export_refuses_for_importers_on_other_nodes(self):
        # A fabric export may be mapped on another node, which never asks.
        out = self.probe("unmapped")
        self.assertTrue(out["quiesce"].startswith("err shared allocation (id 1) was unmapped while still referenced: "
                                                  "a fabric handle of it may be mapped on another node"), out)

    def test_zombie_importer_does_not_keep_quiesce_busy(self):
        # Review (P3): an exited, unreaped peer was asked "maps", got no
        # reply, and was not ESRCH: every quiesce answered busy.
        out = self.probe("zombie_peer")
        self.assertEqual((out["zombie"], out["recorded"]), ("1", "1"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual(out["xpeers_left"], "0", out)

    def test_busy_answer_from_a_possible_exporter_refuses(self):
        # Review (P2): a local process that answered "err busy" to
        # "whosefab" was read as "not ours", and on the fabric path the
        # import passed as memory of another node.
        out = self.probe("busy_exporter", fabric="1")
        self.assertEqual(out["peer"], "0", out)
        self.assertTrue(out["quiesce"].startswith("err busy (a process on this node did not say whether it exported "
                                                  "import of handle"), out)
        self.assertEqual(out["gates_closed"], "0", out)

    def test_verify_mode_registers_no_allocation(self):
        out = self.probe("verify_noreg", stub_env={"NVSNAP_GPUSHARE_VERIFY": "1"})
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual(out["xregs"], "0", out)

    def test_handle_from_remap_import_starts_with_no_retain(self):
        out = self.probe("rtn_new_remote")
        self.assertEqual((out["remap_ok"], out["cur"], out["held_before"]), ("1", "201", "1"), out)
        self.assertEqual(out["held_after"], "0", out)

    def test_remap_proves_ipc_only_again(self):
        out = self.probe("deadipc_mixed")
        self.assertTrue(out["remap"].startswith("err_import_of_id_77_from_pid_"), out)
        self.assertIn("mapped_other_than_by_CUDA_IPC", out["remap"], out)
        self.assertEqual(out["mapped"], "0", out)

    def test_ipc_open_whose_exporter_freed_it_fails_the_remap(self):
        # The backstop in do_remap, for a CUDA IPC open and for a fabric
        # import mapped by cuMemMap (CodeRabbit): the exporter answers
        # "err gone", and remap fails with the freed-export reason.
        for case in ("ipc_gone", "fab_gone"):
            out = self.probe(case)
            self.assertTrue(out["remap"].startswith("err_import_of_id_77_from_pid_"), (case, out))
            self.assertIn("its_exporter_freed_its_last_reference", out["remap"], (case, out))

    def test_silent_live_possible_exporter_refuses(self):
        # A live local process that gives no reply to "whosefab" is unsure,
        # not "not ours": quiesce refuses (cold start), never passes the
        # import as another node's memory.
        out = self.probe("silent_exporter", fabric="1")
        self.assertEqual(out["peer"], "0", out)
        self.assertTrue(out["quiesce"].startswith("err busy (a process on this node did not say whether it exported "
                                                  "import of handle"), out)
        self.assertEqual(out["gates_closed"], "0", out)

    def ipc_dead(self, free, maps, **env):
        e = {"IPC_FREE": free, "IPC_MAPS": maps}
        e.update(env)
        out = self.probe("ipc_dead", stub_env=e)
        self.assertEqual(out["resolved"], "1", out)
        return out

    def test_stale_ipc_mapping_of_freed_memory_gets_the_dead_allocation(self):
        # Option B: UCX's cuda_ipc cache keeps a CUDA IPC mapping of memory
        # its exporter freed through cuMemFree. Both sides quiesce; the
        # importer's remap maps the dead allocation over every granule,
        # and the range reads it.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10))
        self.assertEqual(out["free_r"], "0", out)
        self.assertTrue(out["exporter_quiesce"].startswith("ok"), out)
        self.assertTrue(out["importer_quiesce"].startswith("ok"), out)
        self.assertEqual(out["release_ok"], "1", out)
        self.assertTrue(out["remap"].startswith("ok"), out)
        self.assertEqual((out["granules"], out["mapped5"], out["dead5"]), ("4", "4", "4"), out)
        self.assertEqual((out["maps_down"], out["dead_created"], out["dead_reads"]), ("0", "1", "4"), out)
        # The next checkpoint: release drops it (the one release), remap makes it again.
        self.assertEqual((out["release2_ok"], out["left_after_release2"], out["released2"]), ("1", "0", "1"), out)
        self.assertEqual((out["remap2_ok"], out["mapped_after_remap2"], out["created2"]), ("1", "4", "1"), out)

    def test_live_ipc_import_is_unaffected(self):
        out = self.ipc_dead("none", "ipc")
        self.assertTrue(out["exporter_quiesce"].startswith("ok"), out)
        self.assertTrue(out["importer_quiesce"].startswith("ok"), out)
        self.assertTrue(out["remap"].startswith("ok"), out)
        # Remapped to the exporter's fresh export (an fd import), not the dead allocation.
        self.assertEqual((out["dead5"], out["dead_created"], out["mapped5"]), ("0", "0", "1"), out)
        self.assertNotIn("dead_reads", out)

    def test_cumem_import_of_freed_memory_still_refuses(self):
        # Not every mapping is a CUDA IPC open: not proven, refused on
        # both sides.
        for maps in ("cumem", "mixed"):
            out = self.ipc_dead("free", maps)
            self.assertTrue(out["exporter_quiesce"].startswith("err_export_id_"), (maps, out))
            self.assertIn("was_freed_by_this_process_while_pid", out["exporter_quiesce"], (maps, out))
            self.assertTrue(out["importer_quiesce"].startswith("err_import_of_handle_999"), (maps, out))
            self.assertIn("err_freed_ipc", out["importer_quiesce"], (maps, out))
            self.assertNotIn("remap", out)

    def test_ipc_import_of_memory_not_freed_through_cumemfree_still_refuses(self):
        # Unmapped and released rather than freed: not proven.
        out = self.ipc_dead("unmap", "ipc")
        self.assertTrue(out["exporter_quiesce"].startswith("err_export_id_"), out)
        self.assertIn("err_gone", out["importer_quiesce"], out)
        self.assertNotIn("remap", out)

    def test_failed_free_is_not_proof_the_memory_is_gone(self):
        # CodeRabbit (Major): the exporter's unmap fails, so its mapping
        # (and the memory) survive the cuMemFree: no "err freed ipc", and
        # both sides refuse as before.
        out = self.ipc_dead("free", "ipc", STUB_UNMAP_FAIL_ONCE="0x10000000")
        self.assertNotEqual(out["free_r"], "0", out)  # cuMemFree reports the failure (CodeRabbit)
        self.assertTrue(out["exporter_quiesce"].startswith("err_"), out)
        self.assertIn("err_gone", out["importer_quiesce"], out)
        self.assertNotIn("remap", out)

    def test_failed_unmap_of_a_stale_range_at_release_leaves_it_whole(self):
        # CodeRabbit (Major): the second granule of the dead allocation
        # will not unmap at the next release. The release fails, and the
        # range is mapped whole again (the first granule mapped back), so
        # the rollback resumes with all of it; the dead allocation stays.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_UNMAP_FAIL_ONCE="0x50080000")
        self.assertTrue(out["remap"].startswith("ok"), out)
        self.assertEqual((out["release2_ok"], out["left_after_release2"], out["released2"]), ("0", "4", "0"), out)
        self.assertEqual((out["remap2_ok"], out["mapped_after_remap2"], out["created2"]), ("1", "4", "0"), out)
        # CodeRabbit: mapped back with its access, read through each granule.
        self.assertEqual(out["reads_after_remap2"], "4", out)

    def test_failed_unmap_maps_back_with_the_device_that_backs_it(self):
        # CodeRabbit: the app's access change moved another device to
        # acc[0] since the remap; the map-back uses the dead allocation
        # of the device it was mapped from.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_UNMAP_FAIL_ONCE="0x50080000",
                            STUB_NDEV="2", IPC_ACC_SWAP="1")
        self.assertEqual((out["release2_ok"], out["dead_after_release2"]), ("0", "4"), out)

    def test_broken_stale_range_refuses_remap_and_closes_what_is_left(self):
        # CodeRabbit: a granule neither unmaps (the third) nor maps back
        # (the first). The range is broken: remap refuses it (cold
        # start), and the app's close unmaps only the granules left.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_UNMAP_FAIL_ONCE="0x50100000",
                            STUB_MAP_FAIL_VA="0x50000000", STUB_MAP_FAIL_NTH="2", IPC_CLOSE_AFTER="1")
        self.assertEqual((out["release2_ok"], out["left_after_release2"]), ("0", "2"), out)
        self.assertTrue(out["remap2_ok"] == "0", out)
        self.assertEqual((out["close2"], out["left_after_close2"], out["maps_after_close2"]), ("0", "0", "0"), out)

    def test_granule_whose_map_back_and_cleanup_unmap_fail_is_not_gone(self):
        # Pass 15 (P2): at the second release the third granule will not
        # unmap; mapping the first back works, its access fails, and the
        # cleanup unmap of it fails too. It was recorded as gone (not
        # mapped): the app's close skipped it, and the driver refused the
        # address free under that mapping. A granule is gone only once
        # its unmap succeeded.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_UNMAP_FAIL_ONCE="0x50100000",
                            STUB_SETACC_FAIL_VA="0x50000000", STUB_SETACC_FAIL_NTH="2",
                            STUB_UNMAP_FAIL_VA="0x50000000", STUB_UNMAP_FAIL_NTH="3", STUB_AFREE_STRICT="1",
                            IPC_CLOSE_AFTER="1")
        self.assertEqual(out["release2_ok"], "0", out)
        self.assertEqual(out["remap2_ok"], "0", out)
        self.assertEqual((out["close2"], out["left_after_close2"], out["maps_after_close2"]), ("0", "0", "0"), out)

    def test_granule_left_by_a_failed_dead_map_is_recorded(self):
        # CodeRabbit (#3996): the third granule fails to map and the
        # second will not unmap in the cleanup. Before, nothing recorded
        # it: a retry mapped over it, and close took the whole-range unmap.
        # Now remap refuses (cold start), and close unmaps only that one.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_MAP_FAIL_VA="0x50100000",
                            STUB_MAP_FAIL_NTH="1", STUB_UNMAP_FAIL_ONCE="0x50080000", IPC_RETRY_AND_CLOSE="1")
        self.assertTrue(out["remap"].startswith("err_remap_stale_CUDA_IPC_mapping_0x50000000+2097152:_map_the_dead_"
                                                "allocation"), out)
        self.assertEqual((out["mapped5"], out["maps_down"]), ("1", "1"), out)
        self.assertEqual(out["remap_retry_ok"], "0", out)
        self.assertEqual((out["close"], out["left_after_close"], out["n_maps"]), ("0", "0", "0"), out)

    def test_release_after_a_failed_dead_map_unmaps_the_granule_left(self):
        # CodeRabbit (#3996, DMGDl): the failed remap leaves one granule of
        # the dead allocation mapped (gone). "release" skipped the range (it
        # is down) and released the dead allocation under that granule.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_MAP_FAIL_VA="0x50100000",
                            STUB_MAP_FAIL_NTH="1", STUB_UNMAP_FAIL_ONCE="0x50080000", IPC_FAILED_REMAP_RELEASE="1")
        self.assertEqual((out["mapped5"], out["maps_down"]), ("1", "1"), out)  # as the test above
        self.assertEqual(out["release_after_failed_remap_ok"], "1", out)
        self.assertEqual((out["left_after_release"], out["dead_held"]), ("0", "0"), out)

    def test_importer_churn_past_the_record_table_does_not_refuse(self):
        # Pass 15 (P2): 4,097 exports opened and closed by one live
        # importer, then freed here. The importer maps none: quiesce
        # passes, every time (no latched refusal).
        out = self.probe("xpeer_churn")
        self.assertEqual(out["asked"], "1", out)
        self.assertTrue(out["quiesce1"].startswith("ok"), out)
        self.assertTrue(out["quiesce2"].startswith("ok"), out)

    def test_importer_churn_past_the_record_table_still_finds_a_mapping(self):
        # The same, but the importer still maps one of the freed exports:
        # one whose record the overflow folded, or the one recorded after
        # the overflow. Both refused, every time.
        for keep in ("5", "4096"):
            out = self.probe("xpeer_churn", stub_env={"CHURN_KEEP": keep})
            self.assertEqual(out["asked"], "1", out)
            for q in ("quiesce1", "quiesce2"):
                self.assertIn("was_freed_by_this_process_while_pid", out[q], "keep %s: %s" % (keep, out))

    def test_out_of_memory_for_a_broken_stale_range_at_release_changes_nothing(self):
        # CodeRabbit (3d7b336b7): a granule neither unmaps nor maps back,
        # and the granule map cannot be allocated. It used to abort() the
        # workload. Now the map is reserved before any granule is touched:
        # the release fails with the whole range still mapped.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_UNMAP_FAIL_ONCE="0x50100000",
                            STUB_MAP_FAIL_VA="0x50000000", STUB_MAP_FAIL_NTH="2", IPC_OOM_AT="release2")
        self.assertEqual((out["release2_ok"], out["left_after_release2"], out["dead_after_release2"]), ("0", "4", "4"), out)

    def test_out_of_memory_for_a_failed_dead_map_changes_nothing(self):
        # The same for "remap": out of memory for the granule map, it maps
        # nothing (it used to abort() after a granule failed to unmap).
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_MAP_FAIL_VA="0x50100000",
                            STUB_MAP_FAIL_NTH="1", STUB_UNMAP_FAIL_ONCE="0x50080000", IPC_OOM_AT="remap")
        self.assertTrue(out["remap"].startswith("err_remap_stale_CUDA_IPC_mapping"), out)
        self.assertIn("out_of_memory", out["remap"], out)
        self.assertEqual(out["mapped5"], "0", out)

    def test_out_of_memory_for_a_close_whose_free_fails_changes_nothing(self):
        # The app's close of a stale range whose address free fails: out of
        # memory for the "every granule gone" record, it fails with
        # OUT_OF_MEMORY before unmapping anything (it used to abort()), and
        # a retried close goes on as before.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_AFREE_FAIL_ONCE="0x50000000",
                            IPC_CLOSE_TWICE="1", IPC_OOM_AT="close1")
        self.assertEqual((out["close1"], out["maps_after_close1"]), ("2", "1"), out)  # CUDA_ERROR_OUT_OF_MEMORY
        # CodeRabbit (pass 21, N7): and every granule is still mapped right
        # after it (a close that unmapped one and then failed would leave
        # the record in place too).
        self.assertEqual(out["mapped_after_close1"], "4", out)

    def test_out_of_memory_at_the_first_remap_creates_no_dead_allocation(self):
        # CodeRabbit (pass 21, N2): the first remap on a device created the
        # dead allocation, then failed for want of its granule map, leaving
        # a GPU allocation resident. The map is now reserved first: out of
        # memory, nothing is created and nothing is mapped.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), IPC_OOM_AT="remap")
        self.assertTrue(out["remap"].startswith("err_remap_stale_CUDA_IPC_mapping"), out)
        self.assertIn("out_of_memory", out["remap"], out)
        self.assertEqual((out["dead_created"], out["mapped5"]), ("0", "0"), out)

    def test_failed_address_free_of_a_dead_range_is_retried(self):
        # CodeRabbit (#3996, DMGDr): the close dropped the record before the
        # address free; when the free failed, a retried close found no record
        # and took the driver's legacy close, so the reservation stayed.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), STUB_AFREE_FAIL_ONCE="0x50000000",
                            IPC_CLOSE_TWICE="1")
        self.assertTrue(out["remap"].startswith("ok"), out)
        self.assertNotEqual(out["close1"], "0", out)
        self.assertEqual(out["maps_after_close1"], "1", out)
        self.assertEqual((out["close2"], out["afrees"]), ("0", "1"), out)
        self.assertEqual((out["left_after_closes"], out["maps_after_closes"]), ("0", "0"), out)

    def test_close_waiting_through_a_checkpoint_unmaps_the_dead_granules(self):
        # CodeRabbit (#3996): the app's close chose the whole-range unmap
        # before waiting in the memory gate; the checkpoint then put the
        # dead allocation over the range, one mapping per granule. The
        # choice is now made in the gate.
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(512 << 10), IPC_CLOSE_DURING="1")
        # The close waited in the gate through release and remap (CodeRabbit,
        # DMGDy: a close that started late would pass the checks below).
        self.assertEqual(out["closer_waited"], "1", out)
        self.assertTrue(out["remap"].startswith("ok"), out)
        self.assertEqual((out["mapped5"], out["dead5"]), ("4", "4"), out)  # before the gate opens
        self.assertEqual((out["close_during"], out["left_after_close_during"], out["n_maps_after"]), ("0", "0", "0"),
                         out)

    def test_closing_a_stale_range_unmaps_only_it(self):
        out = self.ipc_dead("free", "two", STUB_GRAN=str(512 << 10))
        self.assertTrue(out["remap"].startswith("ok"), out)
        self.assertEqual((out["dead5"], out["dead6"]), ("4", "4"), out)
        self.assertEqual((out["close"], out["left5"], out["kept6"]), ("0", "0", "4"), out)
        self.assertEqual((out["dead_released"], out["n_maps"]), ("0", "1"), out)

    def test_dead_allocation_out_of_memory_fails_the_remap(self):
        # The exporter's allocation is the only one the GPU holds: the
        # dead allocation cannot be created. Nothing is left mapped.
        out = self.ipc_dead("free", "ipc", STUB_MAX_CREATES="1")
        self.assertTrue(out["importer_quiesce"].startswith("ok"), out)
        self.assertTrue(out["remap"].startswith("err_remap_stale_CUDA_IPC_mapping_0x50000000+2097152:_create_the_dead_"
                                                "allocation"), out)
        self.assertEqual((out["mapped5"], out["maps_down"], out["dead_created"]), ("0", "1", "0"), out)

    def test_stale_range_that_is_not_whole_granules_fails_the_remap(self):
        out = self.ipc_dead("free", "ipc", STUB_GRAN=str(3 << 20))
        self.assertTrue(out["remap"].startswith("err_remap_stale_CUDA_IPC_mapping_0x50000000+2097152:_not_whole_"
                                                "granules"), out)
        self.assertEqual((out["mapped5"], out["maps_down"], out["dead_created"]), ("0", "1", "0"), out)

    def test_restore_does_not_clear_a_peer_that_asks_again(self):
        # Review (P1): a restore changes every start time. A peer that asks
        # again refreshes its record; quiesce then asks it and refuses.
        # Review of 7a8ded97e: with no "load" between (the shift alone), the
        # two start times are two records, never one overwritten.
        for case, recorded in (("rev_restart_start", "2"), ("rev_restart_ctl", "1")):
            out = self.probe(case)
            self.assertEqual((out["resolved"], out["recorded"]), ("11", recorded), out)
            self.assertEqual(out["refreshed"], "1", "%s: the record kept the old start time: %s" % (case, out))
            self.assertTrue(out["quiesce"].startswith("err export id 1 was freed by this process while pid "), out)

    def test_load_makes_recorded_start_times_unknown(self):
        # Review (P1): a peer recorded before a restore, which does not ask
        # again, is asked (start unknown), never cleared unasked.
        out = self.probe("restart_load")
        self.assertEqual((out["resolved"], out["recorded"], out["start_after_load"]), ("1", "1", "0"), out)
        self.assertTrue(out["quiesce"].startswith("err export id 1 was freed by this process while pid "), out)

    def test_listener_that_fails_the_peer_check_is_not_an_unsure_exporter(self):
        # Review (P2): a socket named for a live pid but owned by another
        # process (another pid namespace on a shared network namespace)
        # is not ours, as on main: a remote fabric import still quiesces.
        out = self.probe("rev_foreign_listener", fabric="1")
        self.assertEqual((out["peer"], out["unsure"]), ("0", "0"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_free_after_quiesce_waits_in_the_memory_gate(self):
        # Review (P2): a cuMemFree of an exported allocation after quiesce
        # lost an importer's bytes at release.
        out = self.probe("free_after_quiesce")
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual((out["freed_while_quiesced"], out["waited"], out["id_kept"]), ("0", "1", "1"), out)
        self.assertEqual((out["freed_after"], out["free_r"]), ("1", "0"), out)

    def test_record_of_an_id_already_freed_is_dead(self):
        # Review (P3): a peer that resolves an id this process already
        # freed (the fabric handle record keeps it) is asked at quiesce.
        out = self.probe("rev_dead_record")
        self.assertEqual((out["resolved"], out["recorded"], out["dead"]), ("1", "1", "1"), out)
        self.assertTrue(out["quiesce"].startswith("err "), out)
        self.assertEqual(out["gates_closed"], "0", out)

    def test_silent_live_importer_keeps_quiesce_busy(self):
        # A recorded importer that is alive but gives no reply is not
        # cleared: quiesce refuses as busy (fail closed).
        out = self.probe("rev_silent_importer")
        self.assertEqual((out["resolved"], out["recorded"]), ("1", "1"), out)
        self.assertTrue(out["quiesce"].startswith("err busy (export id 1 was freed"), out)
        self.assertEqual(out["xpeers_left"], "1", out)

    def test_in_place_rollback_load_keeps_recorded_start_times(self):
        # CodeRabbit: only a restore makes start times unknown; an in-place
        # rollback's "load" keeps them, so a reused pid is still cleared.
        out = self.probe("rollback_load")
        self.assertEqual((out["start_kept"], out["alive"]), ("1", "1"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual(out["xpeers_left"], "0", out)

    def test_recycled_importer_pid_is_cleared_unasked(self):
        out = self.probe("recycled_pid")
        self.assertEqual(out["alive"], "1", out)
        self.assertNotIn(out["state"], ("Z", "X"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual(out["xpeers_left"], "0", out)

    def test_importer_whose_leader_exited_is_still_asked(self):
        # The leader is a zombie but the process runs: not cleared.
        out = self.probe("leader_exited")
        self.assertEqual(out["leader_zombie"], "1", out)
        self.assertTrue(out["quiesce"].startswith("err export id 1 was freed by this process while pid "), out)

    def test_full_importer_table_folds_and_asks_the_process(self):
        # Pass 15 (P2): a full table no longer latches a refusal. Its
        # records are folded into one per process, which quiesce asks; a
        # live one that cannot answer may map them: refused.
        out = self.probe("xpeers_full")
        self.assertEqual((out["recorded"], out["folded"]), ("1", "1"), out)
        self.assertTrue(out["quiesce"].startswith("err busy (pid %d, which may map exports" % os.getpid()), out)
        self.assertEqual(out["gates_closed"], "0", out)

    def test_full_importer_table_prunes_gone_processes_first(self):
        out = self.probe("xpeers_full_stale")
        self.assertEqual((out["full"], out["recorded"], out["folded"]), ("4096", "1", "0"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_restored_importers_are_never_pruned_and_quiesce_before_load_refuses(self):
        # Re-review: after a restore and before "load", every live importer's
        # start time differs; the prune must not drop it unasked. Review of
        # 7a8ded97e (P3): a quiesce before "load" would clear them by start
        # time: refused.
        out = self.probe("xpeers_full_restored")
        self.assertEqual((out["full"], out["recorded"], out["folded"]), ("4096", "1", "1"), out)
        self.assertEqual(out["quiesce"], "err this process was restored and has not been loaded yet (\"load\" "
                         "first)", out)

    def test_folded_importer_whose_pid_is_reused_is_cleared_unasked(self):
        # Review of 610a18b47: the importer exited and its pid is a live
        # process's now, with no control socket: not busy forever.
        out = self.probe("fold_reused")
        self.assertEqual((out["folded"], out["dirty"]), ("1", "1"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_folded_importer_whose_pid_is_reused_keeps_the_new_identity(self):
        # Review of 610a18b47 (CodeRabbit): the new process at the pid
        # records a dead id of ours. Asking the folded one recorded the
        # reply with the old start time, and the record was then cleared
        # unasked by it. It is asked "maps" and still maps it: refused.
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "ids 5000", "MAPS_REPLY": "yes", "REUSED": "1"})
        self.assertEqual(out["folded"], "1", out)
        self.assertEqual(out["ids_asked"], "0", out)
        self.assertTrue(out["quiesce"].startswith("err export id 5000 was freed by this process while pid "), out)

    def test_folded_importer_reply_is_recorded_with_the_answering_process_start_time(self):
        # Review of 7a8ded97e (P2): the folded importer's pid is another
        # process's now and its /proc entry cannot be read once, at the
        # check: it is asked, and the new process answers. Its answer is
        # recorded with the start time read then (the new process's),
        # never the folded one, which would clear it unasked: refused, as
        # the new process maps the dead id. With its own earlier record
        # (REUSED=1) too, which the reply must not overwrite.
        # Review of c594ca055 (n5): PROC_FAIL=2 fails the read after the
        # reply too: recorded unknown (asked), never with the folded start.
        for reused, fails in (("1", "1"), ("2", "1"), ("2", "2")):
            out = self.probe("fold_peer", stub_env={"IDS_REPLY": "ids 5000", "MAPS_REPLY": "yes", "REUSED": reused,
                                                    "PROC_FAIL": fails})
            self.assertEqual(out["ids_asked"], "1", (reused, out))
            self.assertTrue(out["quiesce"].startswith("err export id 5000 was freed by this process while pid "),
                            (reused, out))

    def test_quiesce_refuses_when_its_own_start_time_cannot_be_read(self):
        # Review of c594ca055: the load guard fails closed.
        for why in ("recorded", "now"):
            out = self.probe("load_guard", stub_env={"WHY": why})
            self.assertTrue(out["quiesce"].startswith("err_this_process's_start_time_cannot_be_read"), (why, out))

    def test_quiesce_is_allowed_again_after_a_load_reads_its_start_time(self):
        # CodeRabbit (#3996 at c3bbe6bbe): with the start-up read failed,
        # "load" never read the start time again, so quiesce refused for
        # good even once /proc read fine.
        out = self.probe("load_guard", stub_env={"WHY": "recovered"})
        self.assertTrue(out["quiesce"].startswith("ok"), out)
        self.assertEqual(out["xpeer_start"], "0", out)

    def test_a_record_never_takes_another_known_start_time(self):
        # Review of 7a8ded97e: two known start times for one id and pid are
        # two processes: both kept. Unknown replaces a known one.
        out = self.probe("xpeer_starts")
        self.assertEqual(out["two_starts"], "2", out)
        self.assertEqual((out["start0"], out["after_unknown"]), ("0", "2"), out)

    def test_folded_importer_restored_is_still_asked(self):
        # Review of f21746882 (P2): "load" makes every recorded start time
        # unknown, folded records too, and quiesce asks the restored
        # importer, which still maps an id this process freed.
        out = self.probe("restore_fold")
        self.assertEqual(out["folded"], "1", out)
        self.assertEqual(out["starts_after_load"], "0", out)
        self.assertTrue(out["quiesce"].startswith("err export id "), out)
        self.assertIn(" was freed by this process while pid ", out["quiesce"], out)

    def test_folded_importer_answer_other_than_ids_is_busy(self):
        # Review of f21746882 (P3, M9): only "ids" and then ids only.
        for bad in ("err busy", "ids 5x", "ids 1 -2", "ids 99999999999999999999999", "idsx 1"):
            out = self.probe("fold_peer", stub_env={"IDS_REPLY": bad})
            self.assertTrue(out["quiesce"].startswith("err busy (pid "), (bad, out))
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "ids"})  # it maps none: cleared
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_folded_importer_that_maps_too_many_ids_is_refused_not_busy(self):
        # Review of f21746882 (P3, M11): a reply holds XPEER_MAX ids; past
        # that, "err many" is a refusal (cold start), never busy.
        out = self.probe("ids_many", stub_env={"NIMP": "4097"})
        self.assertTrue(out["quiesce"].startswith("err pid "), out)
        self.assertIn("maps more exports of this process than can be recorded", out["quiesce"], out)
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "err many"})
        self.assertTrue(out["quiesce"].startswith("err pid "), out)

    def test_many_live_imports_of_one_export_are_one_id(self):
        # Pass 16 (#3996): 4097 live imports of one allocation are one id,
        # as one import is: recorded again and asked about, never "err
        # many".
        one = self.probe("ids_many", stub_env={"NIMP": "1", "ALIAS": "1"})
        many = self.probe("ids_many", stub_env={"NIMP": "4097", "ALIAS": "1"})
        self.assertTrue(one["quiesce"].startswith("err export id 10000000000000000000 "), one)
        # The same outcome; only the importer's pid (a new process) differs.
        def same(o):
            return re.sub(r"pid [0-9]+", "pid N", o["quiesce"])
        self.assertEqual(same(many), same(one), (one, many))
        self.assertEqual((one["recorded_again"], many["recorded_again"]), ("1", "1"), (one, many))
        # Aliases of two allocations, interleaved: still two ids.
        two = self.probe("ids_many", stub_env={"NIMP": "4097", "ALIAS": "2"})
        self.assertEqual(two["recorded_again"], "2", two)
        self.assertTrue(two["quiesce"].startswith("err export id 1000000000000000000"), two)

    def test_folded_importer_with_most_ids_is_recorded_again(self):
        # 2000 large ids fit one reply (the old 32 KiB reply did not).
        # Each is recorded again, and the shim peer still maps them: refused.
        out = self.probe("ids_many", stub_env={"NIMP": "2000"})
        self.assertEqual(out["recorded_again"], "2000", out)
        self.assertTrue(out["quiesce"].startswith("err export id 1000000000000000"), out)
        self.assertIn(" was freed by this process while pid ", out["quiesce"], out)

    def test_folded_again_while_asked_is_refused(self):
        # Review of f21746882 (M10): two processes each answer 4096 dead
        # ids: recorded again, the table overflows and folds again: not
        # proven, refused.
        ids = "ids " + " ".join(str(2001 + i) for i in range(4096))
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": ids, "FOLDS": "2"})
        self.assertEqual(out["folded"], "2", out)
        self.assertTrue(out["quiesce"].startswith("err "), out)
        self.assertIn("map more exports of this process than can be recorded", out["quiesce"], out)

    def test_folding_out_of_memory_fails_closed(self):
        # Review of f21746882 (P3, M5): no abort. A record that cannot grow
        # the table is folded; one that cannot be folded either is lost,
        # and every quiesce refuses.
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "ids", "OOM": "1"})
        self.assertEqual(out["lost"], "0", out)
        # Review of 610a18b47 (N7): the one folded for want of memory, of
        # a dead id, is asked (its answer here: busy).
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "err busy", "OOM": "1", "NREC": "1"})
        self.assertEqual((out["lost"], out["folded"], out["recorded"]), ("0", "1", "0"), out)
        self.assertTrue(out["quiesce"].startswith("err busy (pid "), out)
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "ids", "OOM": "100000"})
        self.assertEqual(out["lost"], "1", out)
        self.assertTrue(out["quiesce"].startswith("err export importers were not all recorded (out of memory)"), out)

    def test_folded_importer_of_live_ids_only_is_not_asked(self):
        # Review of f21746882 (P3): as a record of a live id is not asked,
        # neither is a folded process none of whose ids died or changed.
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "err busy", "CLEAN": "1"})
        self.assertEqual(out["folded"], "1", out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual(out["ids_asked"], "0", out)

    def test_folded_importer_is_asked_once_an_id_of_it_changes(self):
        # Review of 610a18b47: folded clean, it is asked when one of its
        # ids changes (the app unmaps it) after the fold (N4), when it was
        # changed at the fold (N6), or when it is folded again with dead
        # records (N2). Its answer here: busy.
        for env in ({"UNMAP": "after"}, {"UNMAP": "before"}, {"REFOLD": "1"}):
            out = self.probe("fold_peer", stub_env=dict(env, IDS_REPLY="err busy", CLEAN="1"))
            self.assertEqual(out["folded"], "1", (env, out))
            self.assertEqual(out["ids_asked"], "1", (env, out))
            self.assertTrue(out["quiesce"].startswith("err busy (pid "), (env, out))

    def test_folded_importer_that_exited_is_cleared_unasked(self):
        # A zombie maps nothing (and cannot answer): cleared, not busy.
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "err busy", "ZOMBIE": "1"})
        self.assertEqual(out["folded"], "1", out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_asking_folded_importers_is_bounded(self):
        # Review of f21746882 (P3): all asks together are bounded; past the
        # bound, busy (here 0 s: the second ask is past it).
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "ids", "FOLDS": "2", "ASK_SECS": "0"})
        self.assertTrue(out["quiesce"].startswith("err busy (processes that may map exports of this process did not "
                                                  "all answer which within 0 s)"), out)
        self.assertEqual(out["ids_asked"], "1", out)  # the second is never asked
        out = self.probe("fold_peer", stub_env={"IDS_REPLY": "ids", "FOLDS": "2"})
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual(out["ids_asked"], "2", out)

    def test_live_request_logs_no_stale_reply(self):
        p = subprocess.run([os.path.join(self.tmp, "probe"), "livelog"], capture_output=True, text=True, timeout=60)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        line = [l for l in p.stderr.splitlines() if "live 1:" in l]
        self.assertEqual(len(line), 1, p.stderr)
        self.assertNotIn("QQQQ", line[0], "serve logged an unwritten reply buffer for live: " + line[0][:200])

    def test_balanced_retain_restores_coherently(self):
        # NCCL registers an export with a retain and its release. After the
        # restore, the app maps its own handle again at a new address and
        # writes there: its import must read the write (one allocation).
        # Before, the temporary release was taken for the app's own: the
        # app's handle still named the old memory, and the import read
        # stale data (tenth pass).
        out = self.probe("coherent")
        self.assertEqual((out["quiesce"], out["release0"], out["load0"], out["remap0"]), ("ok quiesced", "1", "1", "1"), out)
        self.assertEqual(out["a"], str(0x5a), out)
        self.assertEqual(out["after_write"], str(0x77), "the app's handle and its import name different memory: %s" % out)

    def test_handle_values_reused_across_two_checkpoints(self):
        # Two exports, two checkpoints, and "load" hands the freed handle
        # values out again, swapped the first time (CodeRabbit: a count
        # kept by value followed the other allocation). Both imports read
        # their own exporter's memory after each restore, and a write
        # through the first one's handle reaches its import only.
        out = self.probe("reuse", stub_env={"STUB_REUSE": "1"})
        self.assertEqual(out["quiesces"], ["ok quiesced", "ok quiesced"], out)
        for c in "01":
            self.assertEqual((out["release" + c], out["load" + c], out["remap" + c]), ("1", "1", "1"), out)
        self.assertEqual((out["a"], out["b"]), (str(0x5a), str(0x6b)), out)
        self.assertEqual((out["after_write"], out["b_after"]), (str(0x77), str(0x6b)), out)

    def test_exporters_last_reference_released_under_its_import_refuses(self):
        # The app unmaps and releases its exported allocation while its own
        # import still maps it. Before, quiesce passed and the restore left
        # the import unmapped ("gone"). Now quiesce refuses, named.
        out = self.probe("lastref")
        self.assertTrue(out["quiesce"].startswith("err import of handle "), out)
        self.assertIn("was freed or unmapped", out["quiesce"])
        self.assertEqual(out["gates_closed"], "0", out)

    def test_peer_exporter_freed_under_an_import_refuses(self):
        # Another process exports; this one imports and maps it. Quiesce
        # passes; once the exporter unmaps and releases its allocation, it
        # cannot give it back at the restore, and this quiesce refuses
        # (the exporter answers "live" by id). Before, it passed and the
        # restore left the import unmapped.
        out = self.probe("peerlive")
        self.assertEqual(out["peer"], "1", out)
        self.assertEqual(out["quiesces"][0], "ok quiesced", out)
        self.assertTrue(out["quiesces"][1].startswith("err import of handle "), out)
        self.assertIn('answers "err gone"', out["quiesces"][1])

    def test_peer_exporter_freed_after_this_process_quiesced_refuses_before_release(self):
        # 13th/14th review: the exporter's app frees its last mapping and
        # handle after this process quiesced, while this import stays
        # mapped. Before, both ranks released and loaded, and remap found
        # the loss only after the last copy was gone. Now the exporter's own
        # quiesce asks this importer ("maps") and refuses, before either
        # rank releases; after the rollback this import reads its bytes.
        out = self.probe("peerfree_late")
        self.assertEqual((out["peer_resolved"], out["quiesce"]), ("1", "ok quiesced"), out)
        self.assertTrue(out.get("exporter_quiesce", "").startswith("err_export_id_"), out)
        self.assertIn("still_maps_it", out["exporter_quiesce"], out)
        self.assertEqual((out.get("rolled_back"), out.get("readable")), ("1", "1"), out)
        self.assertNotIn("release", out, out)  # nothing released

    def test_peer_importer_gone_before_the_exporter_frees_quiesces(self):
        # Control: this process drops its import before the exporter frees
        # its allocation; the exporter asks, hears "no", and quiesces.
        out = self.probe("peerdrop_late")
        self.assertEqual(out["peer_resolved"], "1", out)
        self.assertEqual(out.get("exporter_quiesce"), "ok_quiesced", out)

    def test_mutual_importers_refuse_a_late_free_without_deadlock(self):
        # Each process imports the other's export; the second to quiesce
        # freed its export under this one's import. Its question to this
        # (quiesced) process is answered at once: a refusal, not a timeout.
        out = self.probe("peermutual")
        self.assertEqual((out.get("child_import_names_parent"), out.get("parent_import_names_child")), ("1", "1"), out)
        self.assertTrue(out.get("exporter_quiesce", "").startswith("err_export_id_"), out)
        self.assertIn("still_maps_it", out["exporter_quiesce"], out)
        self.assertLess(int(out["exporter_ms"]), 2000, out)

    def test_peer_exporter_kept_after_this_process_quiesced_remaps_and_reads(self):
        # Control for the test above: the exporter keeps its allocation, so
        # the remap succeeds, and the import reads the exporter's bytes.
        out = self.probe("peerkeep_late")
        self.assertEqual((out["peer_resolved"], out["quiesce"]), ("1", "ok quiesced"), out)
        self.assertEqual((out["remap_ok"], out["mapped"], out["readable"]), ("1", "1", "1"), out)

    def test_retained_reference_held_refuses(self):
        # The app holds a second reference to its export (a retain it
        # keeps). "load" can give back one reference, not two: refused at
        # quiesce, untouched (CodeRabbit). Before, it was saved, and the
        # old memory stayed pinned.
        out = self.probe("heldretain")
        self.assertTrue(out["quiesce"].startswith("err shared allocation (id 1) holds a reference the app retained "
                                                  "and has not released"), out)
        self.assertEqual(out["gates_closed"], "0", out)

    def test_retained_valloc_refuses(self):
        # CodeRabbit (#3996, Major): a retain the app keeps on a cuMemAlloc
        # the shim backs. Before, quiesce passed it: "load" would give the
        # va new memory while the retained handle named the old.
        out = self.probe("vallocretain")
        self.assertTrue(out["quiesce"].startswith("err allocation at 0x10000000 holds a reference the app retained"),
                        out)
        self.assertEqual(out["gates_closed"], "0", out)

    def test_retained_and_released_valloc_quiesces(self):
        # Control: a retain the app released again (NCCL's check).
        out = self.probe("vallocretain_paired")
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_retain_in_flight_is_seen_by_quiesce(self):
        # A retain is inside the driver, not recorded yet, when quiesce
        # runs. Quiesce must not answer until it is recorded, and then
        # refuses the open retain. Before, quiesce passed without it.
        out = self.probe("retaininflight")
        self.assertEqual((out["export"], out["in_driver"], out["contended"]), ("0", "1", "1"),
                         "quiesce never waited for the lock the in-flight retain holds: %s" % out)
        self.assertEqual(out["answered_in_flight"], "0",
                         "quiesce answered while a retain was between the driver and its record: %s" % out)
        self.assertTrue(out["quiesce"].startswith("err shared allocation (id 1) holds a reference the app retained "
                                                  "and has not released"), out)

    def test_retained_import_reference_held_refuses(self):
        # The app keeps a handle it retained at an import's address.
        # "release" drops the import, "remap" moves it, but the retained
        # handle would still name the old memory: refused at quiesce.
        # A retain released at once still checkpoints.
        out = self.probe("importretain")
        self.assertEqual((out["export"], out["import"], out["retain"]), ("0", "0", "0"), out)
        self.assertTrue(out["quiesce"].startswith("err import of handle "), out)
        self.assertIn("holds a reference the app retained", out["quiesce"])
        self.assertEqual(out["gates_closed"], "0", out)
        out = self.probe("importretain_rel")
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_done_import_is_not_brought_back_by_a_reused_handle_value(self):
        # Review (P2): released and unmapped, the import forgets its handle
        # value; a new allocation's retain does not make it live again.
        # Fabric path: the second import is another node's memory.
        out = self.probe("stale_cur_h", fabric="1")
        self.assertEqual((out["n_imps"], out["carries"], out["live_after"]), ("2", "0", "0"), out)
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_import_kept_only_by_a_retained_handle_refuses(self):
        # CodeRabbit (Major): import handle released, a handle retained at
        # its mapping, then the mapping unmapped. The retained handle alone
        # keeps the import: still refused. Released too, it checkpoints.
        out = self.probe("importretain_unmap")
        self.assertEqual((out["export"], out["import"], out["retain"]), ("0", "0", "0"), out)
        self.assertTrue(out["quiesce"].startswith("err import of handle "), out)
        self.assertIn("holds a reference the app retained", out["quiesce"])
        self.assertEqual(out["gates_closed"], "0", out)
        out = self.probe("importretain_unmap_rel")
        self.assertEqual(out["quiesce"], "ok quiesced", out)

    def test_unmapped_after_quiesce_refused_and_rollback_loads(self):
        # The app unmaps its export after quiesce, keeping the handle:
        # release refuses before it changes anything, and the rollback's
        # "load" exports nothing for it. Before, "load" retained a handle at
        # no address and failed, so the rollback stopped (CodeRabbit).
        out = self.probe("unmap_late")
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        if self.held_in_gate(out):
            return
        self.assertTrue(out["release"].startswith("err shared allocation (id 1) was unmapped"), out)
        self.assertEqual((out["untouched"], out["releases"]), ("1", "0"), out)
        self.assertTrue(out["load"].startswith("ok loaded"), "the rollback's load must succeed: %s" % out)

    def test_import_after_quiesce_refused_at_release(self):
        # Another node's memory imported after quiesce, off the fabric
        # path: release refuses before it changes anything. Before, it
        # released and the restore could not import it again (CodeRabbit).
        out = self.probe("late_import")
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        if self.held_in_gate(out):
            return
        self.assertTrue(out["release"].startswith("err fabric handle import of handle "), out)
        self.assertEqual((out["untouched"], out["unmaps"], out["releases"]), ("1", "0", "0"), out)

    def test_export_its_own_gpu_cannot_access_is_refused(self):
        # Two GPUs; only GPU 1 has access to GPU 0's exported allocation.
        # Release copies it in GPU 0's context: before, quiesce took GPU 1's
        # access as enough and the copy failed at release.
        out = self.probe("export", stub_env={"STUB_NDEV": "2", "STUB_ACCESS_ONLY": "1"})
        self.assertTrue(out["quiesce"].startswith("err fabric handle export of allocation 0x10000000 "), out)
        self.assertIn("its GPU 0 has no access to it", out["quiesce"])
        self.assertEqual(out["gates_closed"], "0", out)

    def test_release_refused_untouched_keeps_the_lease(self):
        # Before, any release reply but two fixed ones ended the lease, so
        # a fabric refusal (nothing changed) left the gates closed after
        # the tool exited without a rollback (invariant 7).
        out = self.probe("lease_refused")
        if out["late_done"] == "0":
            # Held in a memory gate, the alias never reaches release, which
            # saves and frees: the app must not run on, so the gates stay
            # closed for the tool's restore.
            self.assertEqual((out["quiesced"], out["release_refused"], out["closed_after_exit"]), ("1", "0", "1"), out)
            return
        self.assertEqual((out["quiesced"], out["release_refused"]), ("1", "1"), out)
        self.assertEqual(out["closed_after_exit"], "0", "the gates stayed closed after the tool exited: %s" % out)

    def test_release_refused_untouched_by_the_control_socket_keeps_the_lease(self):
        # Review: the alias case above may never reach an untouched
        # refusal (a memory gate holds the map). This one always does.
        out = self.probe("lease_untouched")
        self.assertEqual((out["held"], out["release_refused"]), ("1", "1"), out)
        self.assertEqual(out["closed_after_exit"], "0", "the gates stayed closed after the tool exited: %s" % out)

    def test_singly_mapped_fabric_export_quiesces(self):
        for fabric in (None, "1"):
            out = self.probe("export", fabric)
            self.assertEqual(out["export"], "0", out)
            self.assertEqual(out["quiesce"], "ok quiesced", out)
            self.assertEqual((out["untouched"], out["unmaps"], out["releases"]), ("1", "0", "0"), out)

    def test_no_fabric_use_quiesces_as_before(self):
        out = self.probe("plain")
        self.assertEqual(out["quiesce"], "ok quiesced", out)
        self.assertEqual((out["untouched"], out["unmaps"], out["releases"]), ("1", "0", "0"), out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
