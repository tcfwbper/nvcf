#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fault sweep of the shim's fd calls (external review 2026-12-14).

The test_import_keeper probe, built with every accept4, socket, eventfd,
open, opendir, dup2/dup3, F_DUPFD, pidfd_open and pidfd_getfd call of
gpushare.c going through a fault hook. One site (its line in gpushare.c)
is made to fail with EMFILE, ENFILE, EINTR or EAGAIN for its next 50
calls while the probe runs 50 events. Each event is an import and its
release, an export and its release, an IMEX import whose event is held
in use across "quiesce" and "release" (so release puts the wake at its
number), and hold, quiesce, resume. Then the fault is cleared and one
more event runs. Every "resume" must answer ok, the last event's hold,
quiesce and resume must answer ok, the app's fd count must end where a
run without a fault ends, and the probe must finish within its bound.

A thread with a private fd table (unshare(CLONE_FILES)) makes the same
import, export and IMEX import: the shim must not keep or act on a file
of another table at that number.

Run: python3 -I tests/gpushare/host/test_fault_sweep.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import contextlib
import io
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_fd_identity as F  # noqa: E402
import test_import_keeper as K  # noqa: E402

SHIM = os.path.join(F.SRC, "gpushare.c")

HOOKS = r'''
#include <dirent.h>
#include <errno.h>
#include <stdarg.h>
#include <stdlib.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <fcntl.h>
/* The fault: fi_fn's call at line fi_line of gpushare.c fails with fi_err
 * for its next fi_left calls (fi_hits counts them). fi_mute: the test's
 * own requests (ctl) on this thread. */
static const char *volatile fi_fn;
static volatile int fi_line, fi_err;
static int fi_left, fi_hits;
static int fi_hold_copy;
static __thread int fi_mute;
static int fi_hit(const char *fn, const char *file, int line)
{
    const char *f = fi_fn;
    if (fi_mute || !f || strcmp(f, fn) || line != fi_line || !strstr(file, "gpushare.c")) return 0;
    for (int l = __atomic_load_n(&fi_left, __ATOMIC_SEQ_CST); l > 0;)
        if (__atomic_compare_exchange_n(&fi_left, &l, l - 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {
            __atomic_add_fetch(&fi_hits, 1, __ATOMIC_SEQ_CST);
            errno = fi_err;
            return 1;
        }
    return 0;
}
static int fi_accept4(int s, struct sockaddr *a, socklen_t *l, int fl, const char *file, int line)
{
    return fi_hit("accept4", file, line) ? -1 : accept4(s, a, l, fl);
}
static int fi_socket(int d, int t, int p, const char *file, int line)
{
    return fi_hit("socket", file, line) ? -1 : socket(d, t, p);
}
static int fi_eventfd(unsigned v, int fl, const char *file, int line)
{
    return fi_hit("eventfd", file, line) ? -1 : eventfd(v, fl);
}
static int fi_open(const char *file, int line, const char *p, int fl, ...)
{
    va_list ap;
    va_start(ap, fl);
    int m = va_arg(ap, int);
    va_end(ap);
    return fi_hit("open", file, line) ? -1 : open(p, fl, m);
}
static DIR *fi_opendir(const char *p, const char *file, int line)
{
    return fi_hit("opendir", file, line) ? NULL : opendir(p);
}
static int fi_fcntl(const char *file, int line, int fd, int cmd, ...)
{
    va_list ap;
    va_start(ap, cmd);
    long a = va_arg(ap, long);
    va_end(ap);
    if ((cmd == F_DUPFD || cmd == F_DUPFD_CLOEXEC) && fi_hit("dupfd", file, line)) return -1;
    return fcntl(fd, cmd, a);
}
static long fi_syscall(const char *file, int line, long nr, ...)
{
    va_list ap;
    va_start(ap, nr);
    long a = va_arg(ap, long), b = va_arg(ap, long), c = va_arg(ap, long), d = va_arg(ap, long),
         e = va_arg(ap, long);
    va_end(ap);
    if (nr == SYS_pidfd_open && fi_hit("pidfd_open", file, line)) return -1;
    if (nr == SYS_pidfd_getfd && fi_hit("pidfd_getfd", file, line)) return -1;
    return syscall(nr, a, b, c, d, e);
}
static int fi_dup(const char *fn, const char *file, int line) { return fi_hit(fn, file, line); }
#define accept4(s, a, l, f) fi_accept4(s, a, l, f, __FILE__, __LINE__)
#define socket(d, t, p) fi_socket(d, t, p, __FILE__, __LINE__)
#define eventfd(v, f) fi_eventfd(v, f, __FILE__, __LINE__)
#define open(...) fi_open(__FILE__, __LINE__, __VA_ARGS__)
#define opendir(p) fi_opendir(p, __FILE__, __LINE__)
#define fcntl(...) fi_fcntl(__FILE__, __LINE__, __VA_ARGS__)
#define syscall(...) fi_syscall(__FILE__, __LINE__, __VA_ARGS__)
#undef dup3
#define dup3(a, b, f) (fi_dup("dup3", __FILE__, __LINE__) ? -1 : hk_dup3(a, b, f))
'''

UNHOOK = r'''
#undef accept4
#undef socket
#undef eventfd
#undef open
#undef opendir
#undef fcntl
#undef syscall
#undef dup3
'''

CASES = r'''
    if (!strcmp(c, "filate")) {
        alarm(10);
        struct ucopy u = {0};
        int fd = memfd_create("late-import", MFD_CLOEXEC);
        if (fd < 0) return 3;
        ucopy_keep(fd, &u);
        close(fd);
        if (!u.kept) return 3;
        /* Let the keeper take the request, but delay its dup until after
         * the caller gives up and queues the health check's ping. */
        __atomic_store_n(&fi_hold_copy, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&klmu);
        pthread_t t;
        if (pthread_create(&t, NULL, fi_lookup, &u)) return 3;
        for (;;) {
            pthread_mutex_lock(&kqmu);
            int ping = kqs[KQ_C].op == KQ_PING && kqs[KQ_C].waiting;
            pthread_mutex_unlock(&kqmu);
            if (ping) break;
            usleep(1000);
        }
        pthread_mutex_unlock(&klmu);
        pthread_join(t, NULL);
        int live = __atomic_load_n(&kwhosers, __ATOMIC_SEQ_CST);
        __atomic_store_n(&fi_hold_copy, 0, __ATOMIC_SEQ_CST);
        int retry = keeper_health(rep, sizeof(rep));
        printf("live=%d health=%d retry=%d\n", live, fi_health, retry);
        ucopy_drop(&u);
        return 0;
    }
    if (!strcmp(c, "fistderr")) {
        /* A single failed accept with a full blocking stderr. No reader
         * frees up the pipe before the queued resume must have run. */
        alarm(4);
        int p[2];
        start_ctl();
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held") || pipe2(p, O_NONBLOCK)) return 3;
        if (ctl("poll", rep, sizeof(rep))) return 3;  /* hold finished logging */
        char page[4096] = {0};
        while (write(p[1], page, sizeof(page)) > 0) {}
        if (errno != EAGAIN || fcntl(p[1], F_SETFL, 0) || dup2(p[1], 2) < 0) return 3;
        fi_err = EMFILE, fi_line = atoi(argv[3]), fi_left = 1, fi_fn = "accept4";
        if (ctl("resume", rep, sizeof(rep))) return 4;
        printf("hits=%d resumed=%d open=%d\n", fi_hits, !strncmp(rep, "ok resumed", 10),
               !__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST));
        return 0;
    }
    if (!strcmp(c, "fiforkmap")) {
        /* The parent is in cuMemMap, with the range reserved. No thread
         * in the child will ever signal the parent's condition. */
        extern int stub_map_ok;
        stub_map_ok = 1;
        r_map = fi_fork_map;
        if (w_map(4096, 4096, 0, 7, 0)) return 3;
        printf("child_ok=%d\n", fi_child_ok);
        return 0;
    }
    if (!strcmp(c, "fisub")) {
        /* Either the first channel subscription of a re-created root,
         * or the first call on a restored one, fails once. */
        int initial = !strcmp(argv[3], "create");
        real_ioctl = fake_ioctl;
        strcpy(imex_path, "/dev/null");
        int fd = ev_libcuda_fd = open(imex_path, O_RDONLY);
        if (fd < 0) return 3;
        struct rm_alloc a = { .hClass = NV01_ROOT_CLIENT, .hObjectNew = 0x55 };
        struct rm_control cc = { .hClient = 0x55, .cmd = 0x1234 };
        if (!initial) {
            ioctl(fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
            if (n_sub != 1) return 3;
            imex_resubscribe();
        }
        fi_sub_fault = argv[4];
        real_ioctl = fi_sub_ioctl;
        if (!strcmp(fi_sub_fault, "open")) {
            fi_err = EMFILE, fi_line = atoi(argv[5]), fi_left = 50, fi_fn = "open";
        }
        int fds = fdlist(NULL);
        for (int i = 0; i < 50; i++) {
            if (initial && !i) ioctl(fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
            else ioctl(fd, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &cc);
        }
        if (fds < 0 || fds != fdlist(NULL)) return 4;
        int pending = imex_due;
        real_ioctl = fake_ioctl;
        int before = n_sub;
        for (int i = 0; i < 2; i++) ioctl(fd, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &cc);
        printf("hits=%d pending=%d subscribed=%d left=%d\n", fi_hits, pending, n_sub - before, imex_due);
        return 0;
    }
    if (!strcmp(c, "fimc")) {
        extern int stub_map_ok;
        stub_map_ok = 1;
        r_mc_add = fi_mc_add;
        r_mc_bind_mem = fi_mc_bind;
        r_mc_unbind = fi_mc_unbind;
        CUmemGenericAllocationHandle h;
        if (imp_one(&h) || urefs_settle(1) != 1) return 3;
        if (!strcmp(argv[3], "mapfail")) {
            /* The app joins and releases the import while a failing map
             * is in the driver. Its keeper copy stays until map returns. */
            r_map = fi_map_fail;
            if (w_map(4096, 4096, 0, h, 0) != CUDA_ERROR_INVALID_VALUE) return 3;
            printf("kept=%d\n", urefs_settle(0));
            return 0;
        }
        if (w_mc_add(h, 0)) return 3;
        if (!strcmp(argv[3], "bindfail") || !strcmp(argv[3], "addrfail")) {
            r_mc_bind_mem = fi_bind_fail;
            r_mc_bind_addr = fi_addr_fail;
            CUresult r = !strcmp(argv[3], "bindfail") ? w_mc_bind_mem(h, 0, 7, 0, 4096, 0)
                                                      : w_mc_bind_addr(h, 0, 4096, 4096, 0);
            if (r != CUDA_ERROR_INVALID_VALUE) return 3;
            printf("kept=%d\n", urefs_settle(0));
            return 0;
        }
        int map = !strcmp(argv[3], "mapped"), bind = !strcmp(argv[3], "bound");
        if (map && w_map(4096, 4096, 0, h, 0)) return 3;
        if (bind && w_mc_bind_mem(h, 0, 7, 0, 4096, 0)) return 3;
        if (!bind && w_release(h)) return 3;
        if (map && !mcs[0].uc.kept) return 4;
        if (map && w_unmap(4096, 4096)) return 3;
        if (bind && w_mc_unbind(h, 0, 0, 4096)) return 3;
        printf("kept=%d\n", urefs_settle(0));
        return 0;
    }
    if (!strcmp(c, "fisweep")) {
        /* argv[2] env, argv[3] call, argv[4] errno, argv[5] line, argv[6]
         * mute 0|1 (the test's own requests fault too: the client socket). */
        const char *fn = argv[3];
        int er = !strcmp(argv[4], "EMFILE") ? EMFILE : !strcmp(argv[4], "ENFILE") ? ENFILE
               : !strcmp(argv[4], "EINTR") ? EINTR : !strcmp(argv[4], "EAGAIN") ? EAGAIN : 0;
        int line = atoi(argv[5]), mute = atoi(argv[6]);
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED, .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } };
        if (er) fi_err = er, fi_line = line, fi_left = 50, fi_fn = fn;
        start_ctl();
        /* in_gate: a hold, quiesce or release answered ok since the last
         * resume that did; a resume then must answer ok. */
        int resume_bad = 0, ev_bad = 0, in_gate = 0, c25 = -1, c49 = -1;
        char h[256] = "", q[256] = "", r[256] = "", rel[256] = "", first_bad[256] = "";
#define FI_CTL(cmd, b) do { fi_mute = mute; b[0] = 0; ctl(cmd, b, sizeof(b)); fi_mute = 0; } while (0)
        for (int i = 0; i <= 50; i++) {
            if (i == 50) fi_fn = NULL;  /* the last event: no fault */
            CUmemGenericAllocationHandle hi = 0, he = 0;
            if (!imp_one(&hi)) w_release(hi);
            int fd = -1;
            if (!w_mem_create(&he, 2 << 20, &pr, 0)) {
                w_export(&fd, he, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
                if (fd >= 0) close(fd);
                w_release(he);
            }
            __atomic_store_n(&ev_stage, 0, __ATOMIC_SEQ_CST);
            ev_in = 0;
            pthread_t t;
            if (pthread_create(&t, NULL, ev_thread, NULL)) return 3;
            ev_wait_stage(1);
            ev_hold = 1;
            __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
            for (int k = 0; !ev_in && k < 2000; k++) usleep(100);
            FI_CTL("quiesce", q);
            in_gate |= !strncmp(q, "ok", 2);
            FI_CTL("release", rel);
            in_gate |= !strncmp(rel, "ok", 2);
            ev_hold = 0;
            ev_wait_stage(3);
            pthread_join(t, NULL);
            FI_CTL("resume", r);
            if (in_gate && strncmp(r, "ok", 2)) {
                if (!resume_bad++) snprintf(first_bad, sizeof(first_bad), "ev%d:%s", i, r);
            }
            if (!strncmp(r, "ok", 2)) in_gate = 0;
            if (ev_import_status) ev_bad++;
            FI_CTL("hold", h);
            in_gate |= !strncmp(h, "ok", 2);
            FI_CTL("quiesce", q);
            in_gate |= !strncmp(q, "ok", 2);
            FI_CTL("resume", r);
            if (in_gate && strncmp(r, "ok", 2)) {
                if (!resume_bad++) snprintf(first_bad, sizeof(first_bad), "%d:%s", i, r);
            }
            if (!strncmp(r, "ok", 2)) in_gate = 0;
            if (i == 25) c25 = settled_count();
            if (i == 49) c49 = settled_count();
        }
        int after = settled_count();
        sp(h), sp(q), sp(r), sp(first_bad);
        printf("hits=%d resume_bad=%d first_bad=%s ev_import_bad=%d last_hold=%.24s last_quiesce=%.24s "
               "last_resume=%.24s c25=%d c49=%d after=%d gated_at_end=%d\n", fi_hits, resume_bad,
               first_bad[0] ? first_bad : "none", ev_bad, h, q, r, c25, c49, after, in_gate);
        return 0;
    }
    if (!strcmp(c, "ficancel")) {
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup_as(dir, 1)) return 3;
        start_ctl();
        void *waiter(void *arg) {
            struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
            struct rm_alloc a = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2,
                                  .pAllocParms = (uint64_t)(uintptr_t)&fp };
            ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
            if (a.status || (int)fp.pOsEvent < 0) return NULL;
            pthread_cancel(pthread_self());
            struct pollfd q = { -1, POLLIN, 0 };
            if (arg) ppoll(&q, 1, &(struct timespec){1, 0}, NULL);
            else poll(&q, 1, 1000);
            return NULL;
        }
        int baseline = -1;
        for (int i = 0; i < 7; i++) {
            pthread_t t;
            void *r = NULL;
            if (pthread_create(&t, NULL, waiter, (i & 1) ? dir : NULL) ||
                pthread_join(t, &r) || r != PTHREAD_CANCELED) return 3;
            if (!i) baseline = settled_count();
        }
        printf("extra=%d\n", settled_count() - baseline);
        return 0;
    }
    if (!strcmp(c, "fifrozen")) {
        /* void_all stops app threads even if their own release failed.
         * A late verbs handoff can be stopped while it holds rmu. */
        start_ctl();
        char v[256] = "";
        ctl("void 0", v, sizeof(v));
        if (strcmp(v, "ok not released")) return 3;
        pthread_mutex_lock(&rmu);
        alarm(6);
        ctl("void 0 rollback", v, sizeof(v));
        alarm(0);
        pthread_mutex_unlock(&rmu);
        printf("unarmed=%d\n", !strcmp(v, "ok not released"));
        return 0;
    }
    if (!strcmp(c, "fiprivate")) {
        /* A thread with a table of its own (unshare(CLONE_FILES)) imports,
         * exports and makes an IMEX import; the app's file at each of its
         * numbers in the main table must be untouched, and release,
         * resume and a further cycle must still work. */
        /* argv[3] "evonly": the thread makes only the IMEX import. */
        fp_evonly = argc > 3 && !strcmp(argv[3], "evonly");
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        int n0 = settled_count();
        pthread_t t;
        if (pthread_create(&t, NULL, fp_thread, NULL)) return 3;
        fp_wait(1);
        if (fp_stage != 1) { printf("unshare=refused\n"); return 0; }
        int pp[2][2];
        if (pipe(pp[0]) || pipe(pp[1])) return 3;
        fp_n = 4;
        for (int i = 0; i < 4; i++) {
            struct stat s;
            fp_num[i] = pp[i / 2][i % 2];
            fp_ino[i] = fstat(fp_num[i], &s) == 0 ? s.st_ino : 0;
        }
        __atomic_store_n(&fp_stage, 2, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        char q[256] = "", rel[256] = "", r[256] = "", h2[256] = "", q2[256] = "", r2[256] = "";
        ctl("quiesce", q, sizeof(q));
        ctl("release", rel, sizeof(rel));
        ctl("resume", r, sizeof(r));
        int intact = 0;
        for (int i = 0; i < fp_n; i++) {
            struct stat s;
            intact += fstat(fp_num[i], &s) == 0 && s.st_ino == fp_ino[i];
        }
        CUmemGenericAllocationHandle hi = 0;
        int again = imp_one(&hi);
        if (!again) w_release(hi);
        ctl("hold", h2, sizeof(h2));
        ctl("quiesce", q2, sizeof(q2));
        ctl("resume", r2, sizeof(r2));
        for (int i = 0; i < fp_n; i++) close(fp_num[i]);
        sp(q), sp(rel), sp(r), sp(q2), sp(r2);
        printf("imex_channel_named=%d thread_import=%d thread_export=%d thread_ev=%d thread_nums=%d,%d,%d app_nums=%d,%d,%d,%d "
               "app_files_intact=%d/%d quiesce=%.40s release=%.40s resume=%.24s again=%d quiesce2=%.40s resume2=%.24s "
               "before=%d after=%d\n", fp_sub_ok, fp_imp, fp_exp, fp_ev, fp_tnum[0], fp_tnum[1], fp_tnum[2], fp_num[0], fp_num[1],
               fp_num[2], fp_num[3], intact, fp_n, q, rel, r, again, q2, r2, n0, settled_count());
        return 0;
    }

    if (!strcmp(c, "leader")) {
        fp_evonly = 1;
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        int n0 = settled_count();
        pthread_t t;
        if (pthread_create(&t, NULL, leader_witness, NULL)) return 3;
        fp_thread(NULL);
        if (fp_stage != 2) return 4;
        char q[256] = "", rel[256] = "", r[256] = "";
        ctl("quiesce", q, sizeof(q));
        ctl("release", rel, sizeof(rel));
        ctl("resume", r, sizeof(r));
        __atomic_store_n(&fp_stage, 3, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        sp(q), sp(rel), sp(r);
        printf("quiesce=%.40s release=%.40s resume=%.24s leader_before=%d leader_after=%d\n", q, rel, r, n0, settled_count());
        return 0;
    }
'''

HELPERS = r'''
static int fi_health;
static void *fi_lookup(void *arg)
{
    unsigned long long key = 0;
    int mc = 0;
    char why[128];
    ucopy_whose(arg, &key, &mc, NULL);
    fi_health = keeper_health(why, sizeof(why));
    return NULL;
}

static int fi_child_ok;
static CUresult fi_fork_map(CUdeviceptr va, size_t bytes, size_t off, CUmemGenericAllocationHandle h,
                            unsigned long long flags)
{
    pid_t child = fork();
    if (!child) {
        alarm(2);
        _exit(w_unmap(va, bytes) != CUDA_SUCCESS);
    }
    int status;
    fi_child_ok = child > 0 && waitpid(child, &status, 0) == child && WIFEXITED(status) && !WEXITSTATUS(status);
    return CUDA_SUCCESS;
}

static const char *fi_sub_fault;
static int fi_sub_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (req == NV_IOC(NV_ESC_RM_CONTROL, struct rm_control) && ((struct rm_control *)arg)->cmd == CMD_SUBSCRIBE_IMEX) {
        fi_hits++;
        if (!strcmp(fi_sub_fault, "ioctl")) { errno = EAGAIN; return -1; }
        ((struct rm_control *)arg)->status = NV_ERR_OBJECT_NOT_FOUND;
        return 0;
    }
    return fake_ioctl(fd, req, arg);
}

static CUresult fi_mc_add(CUmemGenericAllocationHandle h, CUdevice d) { return CUDA_SUCCESS; }
static CUresult fi_mc_bind(CUmemGenericAllocationHandle h, size_t o, CUmemGenericAllocationHandle mem,
                           size_t off, size_t n, unsigned long long flags) { return CUDA_SUCCESS; }
static CUresult fi_bind_fail(CUmemGenericAllocationHandle h, size_t o, CUmemGenericAllocationHandle mem,
                             size_t off, size_t n, unsigned long long flags)
{
    return w_release(h) || !mcs[0].uc.kept ? CUDA_ERROR_UNKNOWN : CUDA_ERROR_INVALID_VALUE;
}
static CUresult fi_addr_fail(CUmemGenericAllocationHandle h, size_t o, CUdeviceptr va, size_t n, unsigned long long flags)
{
    return fi_bind_fail(h, o, 0, 0, n, flags);
}
static CUresult fi_mc_unbind(CUmemGenericAllocationHandle h, CUdevice d, size_t off, size_t n)
{
    /* Last handle released as the driver completes the last unbind. */
    return w_release(h) || !mcs[0].uc.kept ? CUDA_ERROR_UNKNOWN : CUDA_SUCCESS;
}
static CUresult fi_map_fail(CUdeviceptr va, size_t bytes, size_t off, CUmemGenericAllocationHandle h,
                            unsigned long long flags)
{
    if (w_mc_add(h, 0) || w_release(h) || !mcs[0].uc.kept) return CUDA_ERROR_UNKNOWN;
    return CUDA_ERROR_INVALID_VALUE;
}

/* "fiprivate": the thread with a table of its own. Once it unshared, the
 * main thread puts the app's pipes at the lowest free numbers, the ones
 * the thread's import, export and IMEX event then get in its own table. */
static volatile int fp_sub_ok = -1, fp_evonly, fp_stage, fp_imp = -9, fp_exp = -9, fp_ev = -9, fp_n, fp_num[4], fp_tnum[3];
static ino_t fp_ino[4];
static void fp_wait(int st) { for (int i = 0; __atomic_load_n(&fp_stage, __ATOMIC_SEQ_CST) < st && i < 10000; i++) usleep(1000); }
static void *fp_thread(void *a)
{
    (void)a;
    int u = unshare(CLONE_FILES);
    __atomic_store_n(&fp_stage, u ? 9 : 1, __ATOMIC_SEQ_CST);
    if (u) return NULL;
    fp_wait(2);
    /* libcuda's IMEX subscription, on a channel file of this table's. */
    char chf[96];
    snprintf(chf, sizeof(chf), "%s0", ev_dev);
    int ch = open(chf, O_RDONLY | O_CLOEXEC);
    struct rm_subscribe sub = { (uint64_t)ch, 0, 0 };
    struct rm_control rc = { 7, 7, CMD_SUBSCRIBE_IMEX, 0, (uint64_t)(uintptr_t)&sub, sizeof(sub), 0 };
    ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &rc);
    fp_sub_ok = imex_path[0] && !strcmp(imex_path, chf);
    CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED, .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } };
    CUmemGenericAllocationHandle hi = 0, he = 0;
    int x = fp_evonly ? -1 : memfd_create("peer-export", MFD_CLOEXEC), fd = -1;
    if (!fp_evonly) {
        fp_imp = x < 0 ? -1 : (int)w_import(&hi, (void *)(uintptr_t)x, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
        fp_exp = w_mem_create(&he, 2 << 20, &pr, 0) || w_export(&fd, he, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    }
    struct rm_fabric_import fpi = { .pOsEvent = (uint64_t)-1 };
    struct rm_alloc al = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fpi };
    ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &al);
    fp_ev = (int)al.status;
    fp_tnum[0] = x, fp_tnum[1] = fd, fp_tnum[2] = (int)(long long)fpi.pOsEvent;
    if (fd >= 0) close(fd);
    if (x >= 0) close(x);
    if (hi) w_release(hi);
    if (he) w_release(he);
    if (ch >= 0) close(ch);
    return NULL;
}

/* A sibling keeps the control thread's table when the main thread
 * unshares. It owns the files at the numbers the importer will get. */
static void *leader_witness(void *p) {
    (void)p;
    int pp[2][2];
    fp_wait(1);
    if (fp_stage != 1 || pipe(pp[0]) || pipe(pp[1])) return NULL;
    for (int i=0; i<4; i++) {
        struct stat s;
        fp_num[i] = pp[i / 2][i % 2];
        fp_ino[i] = !fstat(fp_num[i], &s) ? s.st_ino : 0;
    }
    __atomic_store_n(&fp_stage, 2, __ATOMIC_SEQ_CST);
    fp_wait(3);
    int intact = 0;
    for (int i = 0; i < 4; i++) {
        struct stat s;
        intact += fstat(fp_num[i], &s) == 0 && s.st_ino == fp_ino[i];
    }
    printf("app_files_intact=%d/4 app_nums=%d,%d,%d,%d thread_ev=%d thread_event_fd=%d ",intact,fp_num[0],fp_num[1],fp_num[2],fp_num[3],fp_ev,fp_tnum[2]);
    return NULL;
}
'''


def build_probe():
    p = K.PROBE
    p = p.replace('#include "gpushare.c"', HOOKS + '#include "gpushare.c"' + UNHOOK, 1)
    # The fiprivate helpers after the probe's own (ev_thread, imp_one).
    anchor = "int main(int argc, char **argv)\n{"
    p = p.replace(anchor, HELPERS + anchor, 1)
    tail = "    return 2;\n}\n"
    i = p.rindex(tail)
    return p[:i] + CASES + p[i:]


def sites():
    """(call, line) of every hooked call in gpushare.c."""
    pat = re.compile(r'\b(accept4|socket|eventfd|opendir|open|dup3)\s*\(|F_DUPFD(?:_CLOEXEC)?\b|SYS_pidfd_(open|getfd)\b|'
                     r'GPUSHARE_PIDFD_OPEN\(c')
    out = []
    with open(SHIM) as f:
        for n, l in enumerate(f, 1):
            s = l.split("//")[0]
            if s.lstrip().startswith(("*", "/*", "#")):
                continue
            for m in pat.finditer(s):
                g = m.group(0)
                if g.startswith("F_DUPFD"):
                    call = "dupfd"
                elif g.startswith("GPUSHARE_PIDFD_OPEN"):
                    call = "pidfd_open"
                elif g.startswith("SYS_pidfd_"):
                    call = "pidfd_" + m.group(2)
                else:
                    call = m.group(1)
                if s[max(0, m.start() - 1):m.start()] in ("_", ".", ">"):
                    continue
                out.append((call, n))
    return sorted(set(out), key=lambda x: x[1])


ERRNOS = ("EMFILE", "ENFILE", "EINTR", "EAGAIN")


class FaultSweep(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(F.CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = tempfile.mkdtemp()
        t = cls.tmp
        # The shim's sources, with its one member call named like a hooked
        # call parenthesised (no macro expansion; the lines stay the same).
        src = os.path.join(t, "src")
        shutil.copytree(F.SRC, src)
        with open(os.path.join(src, "gpushare.c")) as f:
            text = f.read()
        assert text.count("ibv.open();") == 1
        # Keep the lookup's real copy live through the ping, without
        # shifting line numbers used by the other fault cases.
        assert text.count("close(w->fd);") == 1
        text = text.replace("close(w->fd);",
                            "while (__atomic_load_n(&fi_hold_copy, __ATOMIC_SEQ_CST)) usleep(1000); close(w->fd);")
        with open(os.path.join(src, "gpushare.c"), "w") as f:
            f.write(text.replace("ibv.open();", "(ibv.open)();"))
        for name, text in (("stub.c", F.STUB), ("probe.c", build_probe())):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c")],
                       check=True)
        subprocess.run(["gcc", "-O2", "-rdynamic", "-I", src, "-I", F.CUDA_INC, "-o", os.path.join(t, "probe"),
                        os.path.join(t, "probe.c"), os.path.join(t, "libcuda.so.1"), "-Wl,-rpath," + t, "-ldl",
                        "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, *args):
        p = subprocess.run([os.path.join(self.tmp, "probe")] + list(args), capture_output=True, text=True,
                           timeout=600)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr[-2000:])
        out = dict(kv.split("=", 1) for kv in p.stdout.split() if "=" in kv)
        out["stderr"] = p.stderr
        return out

    def sweep(self, env):
        base = self.probe("fisweep", env, "none", "none", "0", "1")
        self.assertEqual(base["resume_bad"], "0", base)
        rows, bad, injected = [], [], set()
        for call, line in sites():
            for e in ERRNOS:
                mute = "0" if call == "socket" and line == CLIENT_SOCKET_LINE else "1"
                out = self.probe("fisweep", env, call, e, str(line), mute)
                # Pass: never left gated (every resume after an ok hold,
                # quiesce or release answered ok, the last one too), the
                # last hold ok, the last quiesce ok or refused fail-closed
                # (the keeper broken: no checkpoint, the app runs), the fd
                # count flat over events 25..49 and after the fault ends
                # back at the run without a fault or at that count.
                q = out["last_quiesce"]
                final = "ok" if q.startswith("ok") else "refused (keeper broken)" if "keeper_broken" in q else q
                flat = out["c25"] == out["c49"] and out["after"] in (base["after"], out["c49"])
                ok = (out["resume_bad"] == "0" and out["gated_at_end"] == "0" and out["last_hold"].startswith("ok") and
                      out["last_resume"].startswith("ok") and final in ("ok", "refused (keeper broken)") and flat)
                # Some sites belong to the other handoff mode or to a
                # different operation. Still enforce recovery on every row.
                fired = int(out["hits"]) > 0
                if fired:
                    injected.add(e)
                status = "FAIL" if not ok else "pass" if fired else "not-exercised"
                rows.append("%s:%d %s %s hits=%s resume_bad=%s first_bad=%s final_quiesce=%s fds=%s,%s,%s/%s -> %s" % (
                    call, line, e, env, out["hits"], out["resume_bad"], out["first_bad"], final.replace(" ", "_"),
                    out["c25"], out["c49"], out["after"], base["after"], status))
                if not ok:
                    bad.append(rows[-1])
        sys.stderr.write("\n".join(["", "sweep (%s):" % env] + rows) + "\n")
        self.assertEqual(bad, [], "\n".join(bad))
        self.assertEqual(injected, set(ERRNOS), "no injected faults for %s" % sorted(set(ERRNOS) - injected))

    def test_sweep_labels_unreached_sites_and_rejects_an_inactive_hook(self):
        # Line zero never runs. Recovery alone cannot prove fault coverage.
        report = io.StringIO()
        with mock.patch(__name__ + ".sites", return_value=[("open", 0)]), contextlib.redirect_stderr(report):
            with self.assertRaisesRegex(AssertionError, "no injected faults"):
                self.sweep("none")
        self.assertEqual(report.getvalue().count("-> not-exercised"), len(ERRNOS))
        self.assertNotIn("-> pass", report.getvalue())

    def test_sweep_every_fd_call_with_pidfd_getfd(self):
        """Each hooked call site, each errno, up to 50 failing calls: every
        resume ok, the last event's hold/quiesce/resume ok, fds flat."""
        self.sweep("none")

    def test_sweep_every_fd_call_in_socket_mode(self):
        """As above with pidfd_getfd denied (the keeper's socket handoff:
        the sender's socket and the keeper's accept run)."""
        self.sweep("nogetfd")

    def test_recovery_with_full_stderr_after_accept_failure(self):
        with open(SHIM) as f:
            line = next(n for n, s in enumerate(f, 1) if "accept4(listen_fd," in s)
        out = self.probe("fistderr", "none", str(line))
        self.assertEqual((out["hits"], out["resumed"], out["open"]), ("1", "1", "1"), out)

    def test_recovery_after_fork_during_mapping(self):
        self.assertEqual(self.probe("fiforkmap", "none")["child_ok"], "1")

    def test_recovery_after_root_subscription_failure(self):
        with open(SHIM) as f:
            lines = [n for n, s in enumerate(f, 1) if "open(imex_path," in s]
        for when in ("create", "load"):
            for fault in ("open", "ioctl", "status"):
                with self.subTest(when=when, fault=fault):
                    line = lines[-1] if when == "create" else lines[0]
                    out = self.probe("fisub", "none", when, fault, str(line))
                    self.assertEqual((out["hits"], out["pending"], out["subscribed"], out["left"]),
                                     ("50", "1", "1", "0"), out)

    def test_recovery_releases_the_last_multicast_reference(self):
        for state in ("joined", "mapped", "bound", "mapfail", "bindfail", "addrfail"):
            with self.subTest(state=state):
                self.assertEqual(self.probe("fimc", "none", state)["kept"], "0")

    def test_a_cancelled_fd_table_check_leaves_no_descriptors(self):
        self.assertEqual(self.probe("ficancel", "nokcmp")["extra"], "0")

    def test_health_rechecks_a_lookup_started_during_ping(self):
        out = self.probe("filate", "none")
        self.assertEqual((out["live"], out["health"], out["retry"]), ("1", "-2", "0"), out)

    def test_unarmed_rollback_does_not_wait_on_a_frozen_verbs_handoff(self):
        self.assertEqual(self.probe("fifrozen", "none").get("unarmed"), "1")

    def test_an_import_event_belongs_to_the_control_table(self):
        for mode in ("none", "nokcmp"):
            for role in ("leader", "fiprivate"):
                with self.subTest(role=role, mode=mode):
                    out = self.probe(role, mode, "evonly")
                    self.assertEqual(out.get("app_files_intact"), "4/4", out)
                    self.assertNotIn(out.get("thread_ev"), (None, "-9", "0"), out)
                    self.assertTrue(out.get("release", "").startswith("ok"), out)
                    self.assertTrue(out.get("resume", "").startswith("ok"), out)
            # A denied kcmp alone does not make a shared table private.
            out = self.probe("evreuse", mode)
            self.assertEqual((out["import_status"], out["pipe_same"], out["pipe_data"]), ("0", "1", "abc"), out)

    def test_a_thread_with_a_private_fd_table(self):
        """An app thread that unshared its fd table imports, exports and
        makes an IMEX import: the main table's files at those numbers are
        untouched, and release, resume and a later cycle work."""
        for what in ("all", "evonly"):
            out = self.probe("fiprivate", "none", what)
            self.assertEqual(out.get("app_files_intact"), "4/4", "%s: %s" % (what, out))
            self.assertEqual(out.get("imex_channel_named"), "1", "%s: %s" % (what, out))
            self.assertTrue(out.get("resume", "").startswith("ok"), "%s: %s" % (what, out))
            self.assertEqual(out.get("again"), "0", "%s: %s" % (what, out))
            self.assertTrue(out.get("resume2", "").startswith("ok"), "%s: %s" % (what, out))
            self.assertEqual(out.get("after"), out.get("before"), "%s: %s" % (what, out))


def _client_socket_line():
    with open(SHIM) as f:
        lines = f.readlines()
    for n, l in enumerate(lines, 1):
        if l.startswith("static int request_owned("):
            for k in range(n, n + 10):
                if "socket(" in lines[k - 1]:
                    return k
    return -1


CLIENT_SOCKET_LINE = _client_socket_line()

if __name__ == "__main__":
    unittest.main(verbosity=2)
