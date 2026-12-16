#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Invariant 9: the identity of an exported fd is one the app cannot change.

The shim tells "this fd is that export" with kcmp(KCMP_FILE) against a
reference to the export. That reference must not be a number in the fd
table the app shares: the app can close it and put any file there. It is
held by a keeper thread with a fd table of its own (nvsnap-gs-keep), and
every fd the shim points at /dev/null is pointed there in "void", which
runs only with the app's threads frozen.

No GPU: a probe includes gpushare.c against a stub driver whose exports
are memfds, and the real nvsnap-gpu-suspend runs against a stub driver and
a fake rank. The test checks that (each fails on the code before):

  * T1: the app closes its copy of an export and the shim's reference, and
    puts one pipe at both numbers: nothing of it is voided;
  * T2: the app reuses only the reference's number for another file: that
    file survives, the real copy is voided;
  * T3, T4: an export whose reference number went to a later export is
    never answered (whose) or recorded (self-import) as the earlier one;
  * T5: cuMemRelease of an exported, never mapped handle closes no number
    in the app's table;
  * T7: with kcmp denied from the start, nothing is voided and nothing new
    refuses; the void reply says fd-identity-unverified;
  * T7b: kcmp that worked when the keeper started and is denied later
    refuses (fd-identity-unproven, or the keeper broken);
  * T8: "void" with app threads running is refused;
  * T9: the tool refuses to checkpoint a process with a keeper thread;
  * T10: a lock that fails after a release voids frozen before the undo,
    and a freeze that fails there is a failed rollback;
  * T11: a fork child never answers with the parent's identities;
  * the keeper blocks every signal, a process signal never lands on it,
    and a handoff stopped half way does not hold "void" up.
(T6, NCCL's verbs files, is in test_rdma_nccl.py.)

Run: python3 -I tests/gpushare/host/test_fd_identity.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_gate_sync import STUB as GS_STUB  # noqa: E402
from test_sync_open import STUB as TOOL_STUB  # noqa: E402

SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")

REFUSED_EXPORT = ("CUresult cuMemExportToShareableHandle(void *sh, unsigned long long h, int t, unsigned long long f)\n"
                  "{ (void)sh; (void)h; (void)t; (void)f; __atomic_add_fetch(&stub_exports, 1, __ATOMIC_SEQ_CST); "
                  "return 801; }")
# Each export is a new open file (a memfd), as the driver's fd is.
MEMFD_EXPORT = r"""
#define _GNU_SOURCE
#include <sys/mman.h>
CUresult cuMemExportToShareableHandle(void *sh, unsigned long long h, int t, unsigned long long f)
{
    (void)h; (void)t; (void)f;
    __atomic_add_fetch(&stub_exports, 1, __ATOMIC_SEQ_CST);
    int fd = memfd_create("nvexp", MFD_CLOEXEC);
    *(int *)sh = fd;
    return fd < 0;
}
static int stub_imports;
CUresult cuMemImportFromShareableHandle(unsigned long long *h, void *os, int t)
{ (void)os; (void)t; *h = 300 + __atomic_fetch_add(&stub_imports, 1, __ATOMIC_SEQ_CST); return 0; }
"""
assert GS_STUB.count(REFUSED_EXPORT) == 1
STUB = "#define _GNU_SOURCE\n" + GS_STUB.replace(REFUSED_EXPORT, MEMFD_EXPORT.replace("#define _GNU_SOURCE\n", ""))

PROBE = r"""
#define _GNU_SOURCE
#include <stdlib.h>
#include <unistd.h>
/* A keeper slow to answer "drop" (after it closed its references). */
#define GPUSHARE_KEEPER_DROP_HOOK() do { if (getenv("SLOW_DROP")) sleep(3); } while (0)
/* A keeper that has its own table and its sockets checked, then is 3 s
 * late to tell its creator. */
/* recycle: an app thread closes numbers in the app's table and connects to
 * another process there, while the keeper starts. */
static void (*started_hook)(void);
#define GPUSHARE_KEEPER_STARTED_HOOK() do { if (getenv("LATE_KEEPER")) sleep(3); if (started_hook) started_hook(); } while (0)
/* swaptake: an app thread puts another file on the number the keeper just
 * copied, before its kcmp check (a thread closing a number it does not own);
 * the keeper (own table) waits for it. */
static volatile int take_armed, take_num = -1, take_done;
/* abandon: the keeper takes 3 s over one copy (its asker gives up at 2 s);
 * slow_fired: it had its copy when it began. */
static volatile int slow_take, slow_fired, slow_done;
#define GPUSHARE_KEEPER_TAKE_HOOK(num) do { if (__atomic_exchange_n(&take_armed, 0, __ATOMIC_SEQ_CST)) { \
        __atomic_store_n(&take_num, (num), __ATOMIC_SEQ_CST); \
        for (int i_ = 0; i_ < 1000 && !__atomic_load_n(&take_done, __ATOMIC_SEQ_CST); i_++) usleep(1000); } \
        int st_ = __atomic_exchange_n(&slow_take, 0, __ATOMIC_SEQ_CST); \
        if (st_) { __atomic_store_n(&slow_fired, 1, __ATOMIC_SEQ_CST); sleep(st_ > 1 ? st_ : 3); \
                   __atomic_store_n(&slow_done, 1, __ATOMIC_SEQ_CST); } } while (0)
/* Review of #4189 (pass 18, re-aimed in pass 20): an app thread (racer)
 * puts its own socket, in the app's table, on the number of the socket the
 * library hands an fd to the keeper over (RuntimeDefault: no pidfd_getfd),
 * at the instant the library sends on it (ckrace) or has just made it
 * (ckmade). A library with that socket in a table of its own: the hooks
 * fire, and nothing reaches the app's socket or closes its number. */
#include <pthread.h>
#include <sys/socket.h>
#include <sys/un.h>
/* rq_done: the racer ran (rq_put: its dup2 worked); rq_in_time: it had,
 * within race_now's wait, i.e. inside the window the hook holds open. */
static volatile int race_armed, made_armed, race_with = -1, rq_at = -1, rq_go, rq_done, rq_put, rq_in_time;
static void *racer_main(void *a)
{
    (void)a;
    for (int i = 0; i < 20000 && !__atomic_load_n(&rq_go, __ATOMIC_SEQ_CST); i++) usleep(500);
    if (__atomic_load_n(&rq_go, __ATOMIC_SEQ_CST) && rq_at >= 0)
        __atomic_store_n(&rq_put, dup2(race_with, rq_at) == rq_at, __ATOMIC_SEQ_CST);  /* in the app's table */
    __atomic_store_n(&rq_done, 1, __ATOMIC_SEQ_CST);
    return NULL;
}
static int race_now(int at)
{
    rq_at = at;
    __atomic_store_n(&rq_go, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < 2000 && !__atomic_load_n(&rq_done, __ATOMIC_SEQ_CST); i++) usleep(500);
    int in = __atomic_load_n(&rq_done, __ATOMIC_SEQ_CST);
    __atomic_store_n(&rq_in_time, in, __ATOMIC_SEQ_CST);
    return in;
}
static int keeper_peer(int fd)
{
    struct sockaddr_un a;
    socklen_t l = sizeof(a);
    memset(&a, 0, sizeof(a));
    return getpeername(fd, (struct sockaddr *)&a, &l) == 0 && l > sizeof(sa_family_t) + 1 && a.sun_path[0] == 0 &&
           !strncmp(a.sun_path + 1, "nvsnap-gs-keep", 14);
}
static int keeper_sends;  /* messages sent to the keeper's socket */
static ssize_t race_sendmsg(int fd, const struct msghdr *m, int fl)
{
    int kp = keeper_peer(fd);
    if (race_armed && kp) { race_armed = 0; race_now(fd); }
    ssize_t r = sendmsg(fd, m, fl);
    if (kp) __atomic_add_fetch(&keeper_sends, 1, __ATOMIC_SEQ_CST);
    return r;
}
/* cancelexp, stalehand: the next handoff's sender makes its socket only
 * once sock_go is set (5 s at most), so its asker is waiting for it (or
 * has given up on it); sock_slow_in: the sender is there. */
static volatile int sock_slow, sock_slow_in, sock_go;
static int race_socket(int d, int t, int p)
{
    if (sock_slow && d == AF_UNIX && (t & SOCK_NONBLOCK) && (t & 0xf) == SOCK_SEQPACKET &&
        __atomic_exchange_n(&sock_slow, 0, __ATOMIC_SEQ_CST)) {
        __atomic_store_n(&sock_slow_in, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 5000 && !__atomic_load_n(&sock_go, __ATOMIC_SEQ_CST); i++) usleep(1000);
    }
    int s = socket(d, t, p);
    if (made_armed && s >= 0 && d == AF_UNIX && (t & SOCK_NONBLOCK) && (t & 0xf) == SOCK_SEQPACKET) {
        made_armed = 0;
        race_now(s);
    }
    return s;
}
/* Review of #4189 (pass 21, N1): a file whose flush blocks when a copy of
 * it is closed (FUSE, NFS). slow_fd is that file in the app's table; a
 * close_range that closes a copy of it waits while slow_hold (3 s at
 * most). A close_range with CLOSE_RANGE_UNSHARE whose range runs to the
 * top copies nothing at or above its first number, so it closes no copy
 * there (the kernel's rule). */
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <sys/syscall.h>
#ifndef CLOSE_RANGE_UNSHARE
#define CLOSE_RANGE_UNSHARE (1U << 1)
#endif
#ifndef SYS_close_range
#define SYS_close_range 436
#endif
static volatile int slow_fd = -1, slow_hold, slow_blocked;
/* closefail: a thread cannot close its own table (close_range(0, ~0, 0)
 * and the /proc/thread-self/fd listing fail). */
static volatile int close_fail, close_failed;  /* close_failed: own-table closes refused */
/* Fail getdents64 on this thread's fd directory, then change errno on
 * the successful close of that same directory. */
#include <stdio.h>
#include <string.h>
static int task_scan_error, task_close_error, task_scan_fd = -1, task_closed;
static int probe_close(int fd)
{
    int r = close(fd);
    if (r == 0 && fd == task_scan_fd) {
        task_scan_fd = -1;
        task_closed++;
        errno = task_close_error;
    }
    return r;
}
static long probe_syscall(long nr, ...)
{
    va_list ap;
    long a[6];
    va_start(ap, nr);
    for (int i = 0; i < 6; i++) a[i] = va_arg(ap, long);
    va_end(ap);
    if (nr == SYS_getdents64 && task_scan_error) {
        char link[64], path[96], target[96];
        snprintf(link, sizeof(link), "/proc/self/fd/%d", (int)a[0]);
        snprintf(path, sizeof(path), "/proc/%d/task/%ld/fd", getpid(), syscall(SYS_gettid));
        ssize_t n = readlink(link, target, sizeof(target));
        if (n == (ssize_t)strlen(path) && !memcmp(target, path, n)) {
            task_scan_fd = (int)a[0];
            errno = task_scan_error;
            return -1;
        }
    }
    if (close_fail && ((nr == SYS_close_range && a[0] == 0 && a[2] == 0) || nr == SYS_getdents64)) {
        if (nr == SYS_getdents64) __atomic_add_fetch(&close_failed, 1, __ATOMIC_SEQ_CST);  /* its last try */
        errno = EPERM;
        return -1;
    }
    if (nr == SYS_close_range && slow_fd >= 0) {
        unsigned lo = (unsigned)a[0], hi = (unsigned)a[1], fl = (unsigned)a[2], s = (unsigned)slow_fd;
        int closes = s >= lo && s <= hi && !((fl & CLOSE_RANGE_UNSHARE) && hi == ~0U);
        if (closes && fcntl(slow_fd, F_GETFD) >= 0) {
            __atomic_add_fetch(&slow_blocked, 1, __ATOMIC_SEQ_CST);
            for (int i = 0; i < 3000 && __atomic_load_n(&slow_hold, __ATOMIC_SEQ_CST); i++) usleep(1000);
            __atomic_sub_fetch(&slow_blocked, 1, __ATOMIC_SEQ_CST);
        }
    }
    return syscall(nr, a[0], a[1], a[2], a[3], a[4], a[5]);
}
#define syscall(...) probe_syscall(__VA_ARGS__, 0L, 0L, 0L, 0L, 0L, 0L)
#define sendmsg race_sendmsg
#define socket race_socket
#define close(fd) probe_close(fd)
#include "gpushare.c"
#undef close
#undef sendmsg
#undef socket
#undef syscall
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/ptrace.h>
#include <sys/resource.h>
#include <sys/timerfd.h>
#include <sys/wait.h>

#ifndef GPUSHARE_KEEPER_THREAD
#define GPUSHARE_KEEPER_THREAD "nvsnap-gs-keep"
#endif

static const char *link_of(int fd)
{
    static char b[4][256];
    static int k;
    char p[64], *r = b[k++ % 4];
    snprintf(p, sizeof(p), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(p, r, 255);
    r[n < 0 ? 0 : n] = 0;
    return r;
}
static int is(int fd, const char *prefix) { return !strncmp(link_of(fd), prefix, strlen(prefix)); }
/* Is the keeper's slot (in its own table) a file whose path starts so? */
static int kis(int slot, const char *prefix)
{
    char p[96], r[256];
    snprintf(p, sizeof(p), "/proc/self/task/%d/fd/%d", (int)__atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST), slot);
    ssize_t n = readlink(p, r, sizeof(r) - 1);
    r[n < 0 ? 0 : n] = 0;
    return n > 0 && !strncmp(r, prefix, strlen(prefix));
}

/* An export of handle h: the app's fd. */
static int exp_fd(CUmemGenericAllocationHandle h)
{
    int fd = -1;
    return w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) == CUDA_SUCCESS ? fd : -1;
}
/* A number in this process's table, other than fd, open on the same file:
 * the shim's own reference, if it keeps one there. */
static int shim_dup(int fd)
{
    for (int i = 0; i < 1024; i++)
        if (i != fd && fcntl(i, F_GETFD) >= 0 && syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, fd, i) == 0) return i;
    return -1;
}
static void set_last_id(unsigned long long id) { pthread_mutex_lock(&mu); if (n_exps) exps[n_exps - 1].id = id; pthread_mutex_unlock(&mu); }

static int threads_named(const char *comm)
{
    DIR *d = opendir("/proc/self/task");
    int k = 0;
    for (struct dirent *e; d && (e = readdir(d));) {
        char p[64], c[32] = "";
        snprintf(p, sizeof(p), "/proc/self/task/%s/comm", e->d_name);
        FILE *f = e->d_name[0] == '.' ? NULL : fopen(p, "r");
        if (f && fgets(c, sizeof(c), f)) c[strcspn(c, "\n")] = 0, k += !strcmp(c, comm);
        if (f) fclose(f);
    }
    if (d) closedir(d);
    return k;
}
static int keeper_tid(void)
{
    DIR *d = opendir("/proc/self/task");
    int t = 0;
    for (struct dirent *e; d && !t && (e = readdir(d));) {
        char p[64], c[32] = "";
        snprintf(p, sizeof(p), "/proc/self/task/%s/comm", e->d_name);
        FILE *f = e->d_name[0] == '.' ? NULL : fopen(p, "r");
        if (f && fgets(c, sizeof(c), f) && !strcmp(c, GPUSHARE_KEEPER_THREAD "\n")) t = atoi(e->d_name);
        if (f) fclose(f);
    }
    if (d) closedir(d);
    return t;
}

/* Syscalls a and b fail with EPERM from now on, in every thread (as a
 * seccomp profile without them). */
static int deny_two(int a, int b)
{
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)a, 1, 0),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)b, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog p = { 5, f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return -1;
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &p);
}

/* The n syscalls in nrs fail with err from now on, in every thread: a
 * seccomp profile without them (EPERM), or a kernel without them (ENOSYS). */
static int deny_errno(int err, int n, const int *nrs)
{
    struct sock_filter f[16];
    int k = 0;
    if (n < 1 || n > 12) return -1;
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
    for (int i = 0; i < n; i++)  /* match: jump to the errno return, n - i lines on */
        f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)nrs[i], (unsigned char)(n - i), 0);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | (unsigned)err);
    struct sock_fprog p = { (unsigned short)k, f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return -1;
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &p);
}

/* kcmp fails with EPERM from now on, in every thread (as a seccomp
 * profile without it). */
static int deny_kcmp(void)
{
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_kcmp, 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog p = { 4, f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return -1;
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &p);
}

/* by_name: the freeze leaves running every thread with one of the
 * library's names, as the tool did before it asked "tids" (pass 16). */
static int by_name;
/* skip_tid: a thread the freeze leaves running, as one the tool missed. */
static int skip_tid;

/* cmd to this process's control thread with every app thread frozen (as
 * the tool does: not the library's threads, told by "tids"; by their
 * names with by_name or a library without "tids"), from a child. */
static int frozen_request(const char *cmd, char *rep, size_t n)
{
    int p[2];
    if (pipe(p)) return -1;
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
    pid_t parent = getpid(), k = fork();
    if (k < 0) return -1;
    if (!k) {
        int tids[64], nt = 0, own[4], no = 0, asked = 0;
        char path[64], r[512] = "";
        if (!by_name && request(parent, "tids", -1, r, sizeof(r), NULL) == 0 && !strncmp(r, "ok tids", 7)) {
            asked = 1;
            char *t = r + 7;
            int w;
            for (int x; no < 4 && sscanf(t, " %*c:%d:%*u%n", &x, &w) == 1; t += w) own[no++] = x;
        }
        r[0] = 0;
        snprintf(path, sizeof(path), "/proc/%d/task", parent);
        DIR *d = opendir(path);
        for (struct dirent *e; d && (e = readdir(d));) {
            int tid = atoi(e->d_name);
            char cp[96], c[32] = "";
            snprintf(cp, sizeof(cp), "/proc/%d/task/%d/comm", parent, tid);
            FILE *f = tid > 0 ? fopen(cp, "r") : NULL;
            if (f && fgets(c, sizeof(c), f)) c[strcspn(c, "\n")] = 0;
            if (f) fclose(f);
            int mine = 0;
            for (int i = 0; i < no; i++) mine |= own[i] == tid;
            if (tid <= 0 || nt == 64 || tid == skip_tid || (asked ? mine : !strcmp(c, GPUSHARE_THREAD) || !strcmp(c, GPUSHARE_KEEPER_THREAD)))
                continue;
            if (ptrace(PTRACE_SEIZE, tid, 0, 0) || ptrace(PTRACE_INTERRUPT, tid, 0, 0)) _exit(3);
            int st;
            waitpid(tid, &st, __WALL);
            tids[nt++] = tid;
        }
        if (d) closedir(d);
        double t0 = secs();
        request(parent, cmd, -1, r, sizeof(r), NULL);
        snprintf(r + strlen(r), sizeof(r) - strlen(r), "|%.1f", secs() - t0);
        for (int i = 0; i < nt; i++) ptrace(PTRACE_DETACH, tids[i], 0, 0);
        if (write(p[1], r, strlen(r) + 1) < 0) _exit(4);
        _exit(0);
    }
    close(p[1]);
    int st;
    waitpid(k, &st, 0);
    ssize_t got = read(p[0], rep, n - 1);
    close(p[0]);
    rep[got < 0 ? 0 : got] = 0;
    return WIFEXITED(st) && !WEXITSTATUS(st) ? 0 : -1;
}

/* "void" as the tool sends it after a release (frozen); before invariant
 * 9, release voided (void_export_copies, mu held). */
static void void_now(char *rep, size_t n)
{
#ifdef GPUSHARE_FD_KEEPER
    __atomic_store_n(&void_armed, 1, __ATOMIC_SEQ_CST);
    if (frozen_request("void 0", rep, n)) snprintf(rep, n, "err frozen request failed");
#else
    pthread_mutex_lock(&mu);
    int nv = void_export_copies();
    pthread_mutex_unlock(&mu);
    snprintf(rep, n, "ok %d (release)", nv);
#endif
}
static void sp(char *s) { for (; *s; s++) if (*s == ' ') *s = '_'; }

/* An app thread with a file table of its own ("private": unshare;
 * "closerange": close_range(CLOSE_RANGE_UNSHARE) over no open number),
 * that opens IBDIR/uverbs0 there and stays. private_up: 1 once open, -1
 * on failure. */
static int private_up, private_fd = -1;
static void *private_main(void *x)
{
    char p[512];
    snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
    int r = !strcmp((const char *)x, "private") ? unshare(CLONE_FILES)
            : (int)syscall(SYS_close_range, 1000000U, 1000000U, 2U /* CLOSE_RANGE_UNSHARE */);
    private_fd = r ? -1 : open(p, O_RDWR | O_CLOEXEC);
    __atomic_store_n(&private_up, private_fd >= 0 ? 1 : -1, __ATOMIC_SEQ_CST);
    for (;;) usleep(1000);
    return x;
}

/* An app thread, running (skip_tid: its tid). */
static void *plain_main(void *x)
{
    __atomic_store_n(&skip_tid, (int)syscall(SYS_gettid), __ATOMIC_SEQ_CST);
    for (;;) usleep(1000);
    return x;
}

/* An app thread with the control thread's name, running. */
static int namesake_up;
static void *namesake_main(void *x)
{
    prctl(PR_SET_NAME, GPUSHARE_THREAD);
    __atomic_store_n(&namesake_up, 1, __ATOMIC_SEQ_CST);
    for (;;) usleep(1000);
    return x;
}

/* The keeper's state by name ("?" in a build before the states). */
static const char *kst(void)
{
#ifdef NO_KSTATE
    return "?";
#else
    return kstate_name[kget()];
#endif
}
/* "void 0" unfrozen with nothing released: the tool's probe. */
static void probe_void(char *rep, size_t n)
{
    __atomic_store_n(&void_armed, 0, __ATOMIC_SEQ_CST);
    request(getpid(), "void 0", -1, rep, n, NULL);
    sp(rep);
}

/* SigBlk of a thread that blocks every signal it can. */
static char full_blk[64];
static void *block_all(void *a)
{
    sigset_t s;
    char l[256];
    sigfillset(&s);
    pthread_sigmask(SIG_BLOCK, &s, NULL);
    FILE *f = fopen("/proc/thread-self/status", "r");
    while (f && fgets(l, sizeof(l), f))
        if (!strncmp(l, "SigBlk:", 7)) sscanf(l + 7, "%63s", full_blk);
    if (f) fclose(f);
    return a;
}
static volatile int usr1_tid;
static void on_usr1(int s) { (void)s; usr1_tid = gettid(); }
static void *sleeper(void *a) { for (;;) pause(); return a; }
#ifndef NO_KSTATE
static void *hold_klmu(void *a)
{
    pthread_mutex_lock(&klmu);
    __atomic_store_n((int *)a, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n((int *)a, __ATOMIC_SEQ_CST) == 1) usleep(1000);
    pthread_mutex_unlock(&klmu);
    return NULL;
}
#endif
#ifdef GPUSHARE_FD_KEEPER
static void *hold_kmu(void *a) { pthread_mutex_lock(&kmu); __atomic_store_n((int *)a, 1, __ATOMIC_SEQ_CST); pause(); return NULL; }
#endif

/* An independent Unix server (another process) on an abstract address:
 * it echoes every message, and writes to *rp an "M" for each as it comes
 * and an "F" for each fd that came with it (so a server that hangs, as
 * one the library waits on would, has still told what it got). */
static int srv_up(const char *name, int *rp)
{
    struct sockaddr_un sa = { .sun_family = AF_UNIX };
    snprintf(sa.sun_path + 1, sizeof(sa.sun_path) - 1, "%s-%d", name, getpid());
    int l = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0), p[2];
    if (l < 0 || bind(l, (struct sockaddr *)&sa, sizeof(sa)) || listen(l, 1) || pipe2(p, O_CLOEXEC)) return -1;
    pid_t k = fork();
    if (k < 0) return -1;
    if (!k) {
        alarm(10);
        int c = accept(l, NULL, NULL);
        for (char b[256], cb[CMSG_SPACE(4 * sizeof(int))];;) {
            struct iovec iov = { b, sizeof(b) };
            struct msghdr m = { .msg_iov = &iov, .msg_iovlen = 1, .msg_control = cb, .msg_controllen = sizeof(cb) };
            ssize_t r = c < 0 ? -1 : recvmsg(c, &m, 0);
            if (r <= 0) break;
            if (write(p[1], "M", 1) < 0) _exit(4);
            for (struct cmsghdr *h = CMSG_FIRSTHDR(&m); h; h = CMSG_NXTHDR(&m, h))
                if (h->cmsg_level == SOL_SOCKET && h->cmsg_type == SCM_RIGHTS)
                    for (size_t i = 0; i < (h->cmsg_len - CMSG_LEN(0)) / sizeof(int); i++)
                        if (write(p[1], "F", 1) < 0) _exit(4);
            if (send(c, b, (size_t)r, MSG_NOSIGNAL) < 0) break;
        }
        _exit(0);
    }
    close(p[1]);
    *rp = p[0];
    return l;
}
static int srv_connect(const char *name)
{
    struct sockaddr_un sa = { .sun_family = AF_UNIX };
    snprintf(sa.sun_path + 1, sizeof(sa.sun_path) - 1, "%s-%d", name, getpid());
    int s = socket(AF_UNIX, SOCK_SEQPACKET, 0);
    if (s >= 0 && connect(s, (struct sockaddr *)&sa, sizeof(sa))) close(s), s = -1;
    return s;
}
/* The app's own use of its socket s: "hi" comes back (any earlier echo is
 * skipped). Then s is closed and the server's counts are read: "<fds>
 * <messages>". */
static int app_hi(int s, int rp, char *cnt, size_t n)
{
    struct timeval tv = { 3, 0 };
    char b[256];
    int ok = 0;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (send(s, "hi", 3, MSG_NOSIGNAL) == 3)
        for (int i = 0; !ok && i < 4; i++) {
            ssize_t r = recv(s, b, sizeof(b), 0);
            if (r <= 0) break;
            ok = r == 3 && !strcmp(b, "hi");
        }
    close(s);
    int fds = 0, msgs = 0;
    for (char c; read(rp, &c, 1) == 1;) fds += c == 'F', msgs += c == 'M';
    snprintf(cnt, n, "%d_%d", fds, msgs);
    return ok;
}
static void *swap_main(void *x)
{
    for (int i = 0; i < 5000 && __atomic_load_n(&take_num, __ATOMIC_SEQ_CST) < 0; i++) usleep(1000);
    int n = __atomic_load_n(&take_num, __ATOMIC_SEQ_CST);
    if (n >= 0 && dup2(*(int *)x, n) == n) __atomic_store_n(&take_done, 1, __ATOMIC_SEQ_CST);
    return x;
}
static volatile int rc_go, rc_done, rc_fd = -1, rc_want = -1;
/* The highest number open now, plus one. */
static int above_all(void)
{
    int hi = 0;
    for (int i = 0; i < 1024; i++) if (fcntl(i, F_GETFD) >= 0) hi = i;
    return hi + 1;
}
/* The keeper's hook: an app thread recycles every number above the
 * export's; wait for it. */
/* After a slow take: the keeper has finished that request, and served a
 * ping after it (its loop runs one request at a time). */
static int slow_settled(void)
{
    for (int i = 0; i < 1000 && !__atomic_load_n(&slow_done, __ATOMIC_SEQ_CST); i++) usleep(10000);
    return __atomic_load_n(&slow_done, __ATOMIC_SEQ_CST) && kreq(KQ_C, KQ_PING, 0, 0, 0, 2000) == 0;
}

/* kqmuheld: a thread holding the keeper's request lock 3 s, as a keeper
 * stopped inside it would. */
static int kh_in;
static void *kqmu_holder(void *x)
{
    pthread_mutex_lock(&kqmu);
    __atomic_store_n(&kh_in, 1, __ATOMIC_SEQ_CST);
    sleep(3);
    pthread_mutex_unlock(&kqmu);
    return x;
}

/* leader: an app thread that exports and asks after the main thread
 * exited, then ends the process. */
static void *leader_main(void *x)
{
    char rep[512] = "", r2[512] = "";
    int gone = 0;
    for (int i = 0; i < 2000 && !gone; i++) {  /* the main thread gone (zombie), seen */
        char p[64], st = 0;
        snprintf(p, sizeof(p), "/proc/self/task/%d/stat", (int)getpid());
        FILE *f = fopen(p, "r");
        if (f) { if (fscanf(f, "%*d (%*[^)]) %c", &st) != 1) st = 0; fclose(f); }
        gone = f && st == 'Z';
        if (!gone) usleep(1000);
    }
    if (!gone) _exit(3);
    int a = exp_fd(7);
    int kept = n_krefs;
    probe_void(rep, sizeof(rep));
    request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
    printf("export=%d kept=%d kstate=%s probe=%s quiesce=%s\n", a >= 0, kept, kst(), rep, r2);
    fflush(stdout);
    _exit(0);
    return x;
}

static void rc_hook(void)
{
    __atomic_store_n(&rc_go, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < 5000 && !__atomic_load_n(&rc_done, __ATOMIC_SEQ_CST); i++) usleep(1000);
}
static void *rc_main(void *x)
{
    while (!__atomic_load_n(&rc_go, __ATOMIC_SEQ_CST)) usleep(1000);
    /* Every number above those open before the export closed (where a
     * library would keep its own fds), then a connection to the server. */
    int swept = syscall(SYS_close_range, (unsigned)rc_want, ~0U, 0) == 0;  /* else the setup fails */
    rc_fd = swept ? srv_connect("gs-recycle") : -1;
    __atomic_store_n(&rc_done, 1, __ATOMIC_SEQ_CST);
    return x;
}

/* cancelexp: an app thread that exports, then waits to be cancelled
 * (cancel_exported: its export returned). */
static volatile int cancel_exported;
static void *cancel_main(void *a)
{
    if (a == (void *)2) {  /* cancelgateunmap: another wrapper in the memory gate */
        w_unmap(0x7f0000000000ULL, 2UL << 20);
        __atomic_store_n(&cancel_exported, 1, __ATOMIC_SEQ_CST);
    } else if (a) {  /* cancelrdma: a verbs file handed over (libnvsnap_ibv's call) */
        int fd = memfd_create("verbs", MFD_CLOEXEC);
        if (fd >= 0) nvsnap_gpushare_rdma_fd(fd, 1), __atomic_store_n(&cancel_exported, 1, __ATOMIC_SEQ_CST);
    } else if (exp_fd(8) >= 0) __atomic_store_n(&cancel_exported, 1, __ATOMIC_SEQ_CST);
    for (;;) pause();
    return NULL;
}

/* The GPU is full. Either copy of the export (app or keeper) pins the
 * first allocation even after cuMemRelease, leaving no room to reload it. */
static int exported, slot_a;
static int pinned(void) { return is(exported, "/memfd:nvexp") || kis(slot_a, "/memfd:nvexp"); }
static int export_alloc(CUdeviceptr va)
{
    CUmemGenericAllocationHandle h;
    if (w_retain(&h, (void *)(uintptr_t)va)) return -1;
    int fd = exp_fd(h);
    return w_release(h) ? -1 : fd;
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    char rep[512] = "", r2[512] = "";
    if (!strcmp(c, "taskgone") || !strcmp(c, "taskio")) {
        int gone = !strcmp(c, "taskgone");
        task_scan_error = gone ? ESRCH : EIO;
        task_close_error = gone ? EPERM : ENOENT;
        int files, maps, channels;
        int rc = rdma_all(&files, &maps, &channels);
        int err = errno;
        printf("closed=%d rc=%d io_error=%d\n", task_closed, rc, err == EIO);
        return 0;
    }
    start_ctl();
    if (!strcmp(c, "first") || !strcmp(c, "second") || !strcmp(c, "both")) {
        extern int stub_map_ok, (*stub_full)(void);
        extern unsigned long long stub_bad_copy;
        stub_map_ok = 1;
        CUdeviceptr a, b;
        if (w_alloc(&a, 2UL << 20) || w_alloc(&b, 2UL << 20) || n_vallocs != 2) return 3;
        CUmemGenericAllocationHandle h_b = vallocs[1].h;
        int original = export_alloc(a), second = export_alloc(b), other = open("/dev/zero", O_RDONLY);
        if (original < 0 || second < 0 || other < 0 || n_exps != 2) return 3;
        slot_a = exps[0].slot;
        if (!kis(slot_a, "/memfd:nvexp")) return 3;
        /* A historical import the app already released is no progress. */
        CUmemGenericAllocationHandle ih;
        if (w_import(&ih, (void *)(uintptr_t)second, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) || w_release(ih)) return 3;
        /* The app keeps a duplicate, reusing the original number for an unrelated file. */
        if ((exported = dup(original)) < 0 || dup2(other, original) < 0) return 3;
        stub_bad_copy = !strcmp(c, "first") ? a : !strcmp(c, "second") ? b : 0;
        stub_full = pinned;
        request(getpid(), "quiesce", -1, rep, sizeof(rep), NULL); sp(rep);
        request(getpid(), "release", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("quiesce=%s release=%s dropped=%d%d\n", rep, r2, vallocs[0].dropped, vallocs[1].dropped);
        if (frozen_request("void 0 rollback", rep, sizeof(rep))) return 3;
        sp(rep);
        request(getpid(), "load", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("void=%s voided=%d kept=%d keeper=%d other=%d load=%s same_b=%d exps=%d\n", rep,
               is(exported, "/dev/null") && is(second, "/dev/null"),
               is(exported, "/memfd:nvexp") && is(second, "/memfd:nvexp"),
               !!keeper_tid(), is(original, "/dev/zero"), r2, vallocs[1].h == h_b, n_exps);
        if (strncmp(r2, "ok", 2)) return 0;
        request(getpid(), "remap", -1, rep, sizeof(rep), NULL); sp(rep);
        request(getpid(), "resume", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("remap=%s resume=%s\n", rep, r2);
        if (strncmp(r2, "ok", 2)) return 0;
        int again = export_alloc(b);
        if (again < 0) return 3;
        request(getpid(), "whose", again, rep, sizeof(rep), NULL); sp(rep);
        request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("whose=%s again=%s\n", rep, r2);
        return 0;
    }
    if (!strcmp(c, "t7") && deny_kcmp()) return 3;
    if (!strcmp(c, "t1")) {
        int a = exp_fd(7), d = shim_dup(a), p[2];
        if (a < 0 || pipe(p)) return 3;
        close(a);
        if (d >= 0) close(d);
        dup2(p[0], a);
        if (d >= 0) dup2(p[0], d);
        close(p[0]);
        void_now(rep, sizeof(rep));
        sp(rep);
        printf("shim_dups=%d pipe_kept=%d void=%s keepers_left=%d\n", d >= 0, is(a, "pipe:") && (d < 0 || is(d, "pipe:")),
               rep, threads_named(GPUSHARE_KEEPER_THREAD));
        return 0;
    }
    if (!strcmp(c, "t2")) {
        int a = exp_fd(7), d = shim_dup(a), f = open("/dev/zero", O_RDONLY);
        if (a < 0 || f < 0) return 3;
        if (d >= 0) { close(d); dup2(f, d); }
        int n2 = dup(f);
        void_now(rep, sizeof(rep));
        /* The keeper exits at "void" (CRIU records one fd table per
         * process); no thread of it may stay for the checkpoint. */
        int keepers = 0;
        for (int i = 0; i < 300 && (keepers = threads_named(GPUSHARE_KEEPER_THREAD)); i++) usleep(10000);
        printf("unrelated_kept=%d real_voided=%d keepers_after_void=%d\n",
               is(f, "/dev/zero") && is(n2, "/dev/zero") && (d < 0 || is(d, "/dev/zero")), is(a, "/dev/null"),
               keepers);
        return 0;
    }
    if (!strcmp(c, "t3") || !strcmp(c, "t4")) {
        int a = exp_fd(7);
        set_last_id(101);
        int d = shim_dup(a);
        if (d >= 0) close(d);
        int b = exp_fd(8);
        set_last_id(102);
        if (!strcmp(c, "t3")) {
            request(getpid(), "whose", b, rep, sizeof(rep), NULL);
            sp(rep);
            printf("whose=%s\n", rep);
        } else {
            CUmemGenericAllocationHandle h = 0;
            if (w_import(&h, (void *)(uintptr_t)b, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) return 3;
            printf("key=%llu\n", n_imps ? imps[n_imps - 1].key : 0ULL);
        }
        return 0;
    }
    if (!strcmp(c, "t5")) {
        int a = exp_fd(9), d = shim_dup(a), own = open("/dev/zero", O_RDONLY);
        if (a < 0 || own < 0) return 3;
        if (d >= 0) { close(d); dup2(own, d); close(own); own = d; }
        w_release(9);
        printf("own_kept=%d\n", is(own, "/dev/zero"));
        return 0;
    }
    if (!strcmp(c, "t7") || !strcmp(c, "t7b")) {
        int a = exp_fd(7);
        set_last_id(101);
        if (!strcmp(c, "t7b") && deny_kcmp()) return 3;
        request(getpid(), "whose", a, r2, sizeof(r2), NULL);
        CUmemGenericAllocationHandle h = 0;
        int b = dup(a);
        if (w_import(&h, (void *)(uintptr_t)b, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) return 3;
        unsigned long long key = n_imps ? imps[n_imps - 1].key : 0ULL;
        void_now(rep, sizeof(rep));
        sp(rep); sp(r2);
        printf("copy_voided=%d whose=%s key=%llu void=%s\n", is(a, "/dev/null"), r2, key, rep);
        return 0;
    }
    if (!strcmp(c, "r1") && (!strcmp(getenv("R1"), "private") || !strcmp(getenv("R1"), "closerange"))) {
        /* External review 2026-12-14: a thread with a file table of its
         * own (unshare(CLONE_FILES), or close_range(CLOSE_RANGE_UNSHARE)
         * closing nothing) opens a verbs file after "release" answered,
         * and stays (frozen with the others). "void" must fail on it. */
        if (exp_fd(7) < 0) return 3;
        pthread_t pt;
        if (pthread_create(&pt, NULL, private_main, (void *)getenv("R1"))) return 3;
        while (!__atomic_load_n(&private_up, __ATOMIC_SEQ_CST)) usleep(1000);
        if (private_up < 0) return 3;
        void_now(rep, sizeof(rep));
        sp(rep);
        char lp[64], l[512], want[512];
        snprintf(lp, sizeof(lp), "/proc/self/fd/%d", private_fd);
        snprintf(want, sizeof(want), "%s/uverbs0", getenv("IBDIR"));
        ssize_t k = readlink(lp, l, sizeof(l) - 1);
        printf("void=%s armed_after=%d doomed=%d main_sees=%d\n", rep, __atomic_load_n(&void_armed, __ATOMIC_SEQ_CST),
               ibv_doomed_here, k > 0 && (l[k] = 0, !strcmp(l, want)));
        return 0;
    }
    if (!strcmp(c, "r1")) {
        /* R2 (#4188 with #4189): after "release" answered ("void" armed),
         * before the freeze, a verbs file is opened (R1=open: by the app,
         * no keeper copy; handed: by libnvsnap_ibv, handed over with the
         * memory gate closed, as after "quiesce": unkept (KU_GATED) or
         * kept, by the keeper's mode; nccl: with NCCL's verbs fenced and
         * released), or a device is mapped and its file closed (map). "void"
         * must answer "err rdma-left: ...", never ok, and disarm (its
         * voiding is done; the tool rolls back). none: nothing of RDMA. */
        const char *how = getenv("R1") ? getenv("R1") : "none";
        char p[512];
        snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
        if (exp_fd(7) < 0) return 3;
        int fd = strcmp(how, "none") ? open(p, O_RDWR | O_CLOEXEC) : -2;
        if (fd == -1) return 3;
        if (!strcmp(how, "map")) {
            if (mmap(NULL, 4096, PROT_READ, MAP_SHARED, fd, 0) == MAP_FAILED) return 3;
            close(fd);
        }
        if (!strcmp(how, "nccl")) __atomic_store_n(&ibv_fenced_here, 1, __ATOMIC_SEQ_CST);
        if (!strcmp(how, "handed")) {
            __atomic_store_n(&mgate.closed, 1, __ATOMIC_SEQ_CST);
            nvsnap_gpushare_rdma_fd(fd, 1);
            __atomic_store_n(&mgate.closed, 0, __ATOMIC_SEQ_CST);
        }
        if (!strcmp(how, "devx")) {  /* a DEVX channel left (the probe names timerfds so) */
            close(fd);
            if (timerfd_create(CLOCK_MONOTONIC, TFD_CLOEXEC) < 0) return 3;
        }
        void_now(rep, sizeof(rep));
        sp(rep);
        int armed = __atomic_load_n(&void_armed, __ATOMIC_SEQ_CST);
        if (frozen_request("void 0", r2, sizeof(r2))) snprintf(r2, sizeof(r2), "err frozen request failed");
        sp(r2);
        printf("void=%s armed_after=%d again=%s doomed=%d\n", rep, armed, r2, ibv_doomed_here);
        return 0;
    }
    if (!strcmp(c, "t8")) {
        if (exp_fd(7) < 0) return 3;
#ifdef GPUSHARE_FD_KEEPER
        __atomic_store_n(&void_armed, 1, __ATOMIC_SEQ_CST);  /* as after a release */
#endif
        request(getpid(), "void 0", -1, rep, sizeof(rep), NULL);
        sp(rep);
        printf("void=%s\n", rep);
        return 0;
    }
    if (!strcmp(c, "t11")) {
        int a = exp_fd(7);
        set_last_id(101);
        int p[2];
        if (a < 0 || pipe(p)) return 3;
        pid_t k = fork();
        if (!k) {
            start_ctl();
            char w[128] = "", o[256];
            request(getpid(), "whose", a, w, sizeof(w), NULL);
            CUmemGenericAllocationHandle h = 0;
            int b = dup(a);
            /* The parent is the exporter (it answers "whose"); the child
             * must never take the export for its own. */
            int self = 9;
            if (!w_import(&h, (void *)(uintptr_t)b, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR))
                self = n_imps && imps[n_imps - 1].peer == getpid();
            /* Its own new export: its own keeper (not the parent's tid,
             * which does not exist here), so "whose" answers it. */
            char w2[128] = "";
            int c = exp_fd(9);
            if (c >= 0) set_last_id(202);
            request(getpid(), "whose", c, w2, sizeof(w2), NULL);
            sp(w); sp(w2);
            snprintf(o, sizeof(o), "child_whose=%s child_self=%d child_own=%s", w, self, w2);
            if (write(p[1], o, strlen(o) + 1) < 0) _exit(4);
            _exit(0);
        }
        close(p[1]);
        waitpid(k, NULL, 0);
        char o[256] = "";
        if (read(p[0], o, sizeof(o) - 1) < 0) return 4;
        request(getpid(), "whose", a, rep, sizeof(rep), NULL);
        sp(rep);
        printf("%s parent_whose=%s\n", o, rep);
        return 0;
    }
    if (!strcmp(c, "forkrefused")) {
        /* A refused handoff marks the parent (its export has no
         * reference); a fork child has none of the parent's references. */
        if (exp_fd(7) < 0) return 3;  /* the keeper is up (its fork handler registered) */
        mark_handoff_refused("test");
        int p[2];
        if (pipe(p)) return 3;
        pid_t k = fork();
        if (!k) {
            char w[160] = "", o[256];
            int h = keeper_health(w, sizeof(w));
            sp(w);
            snprintf(o, sizeof(o), "child_health=%d child_why=%s", h, w[0] ? w : "-");
            if (write(p[1], o, strlen(o) + 1) < 0) _exit(4);
            _exit(0);
        }
        close(p[1]);
        waitpid(k, NULL, 0);
        char o[256] = "", w[160] = "";
        if (read(p[0], o, sizeof(o) - 1) < 0) return 4;
        int h = keeper_health(w, sizeof(w));
        sp(w);
        printf("%s parent_health=%d parent_why=%s\n", o, h, w[0] ? w : "-");
        return 0;
    }
    if (!strcmp(c, "hygiene")) {
        if (exp_fd(7) < 0) return 3;
        int kt = keeper_tid();
        char p[64], l[256], blk[64] = "";
        snprintf(p, sizeof(p), "/proc/self/task/%d/status", kt);
        FILE *f = kt ? fopen(p, "r") : NULL;
        while (f && fgets(l, sizeof(l), f))
            if (!strncmp(l, "SigBlk:", 7)) sscanf(l + 7, "%63s", blk);
        if (f) fclose(f);
        pthread_t bt;
        pthread_create(&bt, NULL, block_all, NULL);
        pthread_join(bt, NULL);
        /* The app handles SIGUSR1 on its threads; the main thread blocks it,
         * so the kernel picks another thread that does not. */
        signal(SIGUSR1, on_usr1);
        pthread_t st;
        pthread_create(&st, NULL, sleeper, NULL);  /* an app thread that takes it */
        sigset_t s;
        sigemptyset(&s);
        sigaddset(&s, SIGUSR1);
        pthread_sigmask(SIG_BLOCK, &s, NULL);
        int on_keeper = 0, landed = 0;
        for (int i = 0; i < 20; i++) {
            usr1_tid = 0;
            kill(getpid(), SIGUSR1);
            for (int t = 0; t < 200 && !usr1_tid; t++) usleep(1000);
            landed += usr1_tid != 0;
            on_keeper += kt && usr1_tid == kt;
        }
        printf("keeper=%d sigblk=%s full=%s landed=%d on_keeper=%d\n", kt != 0, blk[0] ? blk : "none", full_blk, landed,
               on_keeper);
        return 0;
    }
    if (!strcmp(c, "slowkeeper")) {
        /* The keeper is slow to start (LD_PRELOAD delays its prctl 3 s):
         * given up after 2 s, the export falls back to a dup. The numbers
         * of H's and C's ends are then the app's; the late keeper must
         * write nothing to them and keep no copy of the app's files. */
        double t0 = secs();
        int a = exp_fd(7);
        double t1 = secs();
        if (a < 0) return 3;
        set_last_id(101);
        int s1[2], s2[2];
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, s1) || socketpair(AF_UNIX, SOCK_STREAM, 0, s2)) return 3;
        printf("export_secs=%.1f kstate=%s shim_dup=%d\n", t1 - t0, kst(), shim_dup(a) >= 0);
        sleep(3);
        int stray = 0, fds[4] = { s1[0], s1[1], s2[0], s2[1] };
        for (int i = 0; i < 4; i++) {
            char b[64];
            stray += recv(fds[i], b, sizeof(b), MSG_DONTWAIT) > 0;
        }
        close(s1[1]); close(s2[1]);
        struct pollfd p[2] = { { s1[0], POLLIN, 0 }, { s2[0], POLLIN, 0 } };
        poll(p, 2, 500);
        request(getpid(), "whose", a, rep, sizeof(rep), NULL); sp(rep);
        probe_void(r2, sizeof(r2));
        printf("stray_writes=%d keepers=%d eof=%d whose=%s probe=%s\n", stray, threads_named(GPUSHARE_KEEPER_THREAD),
               (p[0].revents & (POLLHUP | POLLIN)) && (p[1].revents & (POLLHUP | POLLIN)), rep, r2);
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s after=%s\n", rep, kst());
        return 0;
    }
    if (!strcmp(c, "latekeeper")) {
        /* The keeper is ready only after its creator gave up (2 s): it must
         * exit, not serve sockets whose other ends are closed, and the
         * fallback (down) must stay as it is. */
        double t0 = secs();
        int a = exp_fd(7);
        double t1 = secs();
        if (a < 0) return 3;
        set_last_id(101);
        printf("export_secs=%.1f kstate=%s\n", t1 - t0, kst());
        sleep(3);
        request(getpid(), "whose", a, rep, sizeof(rep), NULL); sp(rep);
        printf("later=%s keepers=%d whose=%s\n", kst(), threads_named(GPUSHARE_KEEPER_THREAD), rep);
        return 0;
    }
    if (!strcmp(c, "namesake")) {
        /* Pass 16: an app thread takes the control thread's name. A freeze
         * that goes by name leaves it running; "void" must refuse, before it
         * replaces anything. */
        int a = exp_fd(7);
        if (a < 0) return 3;
        pthread_t t;
        if (pthread_create(&t, NULL, namesake_main, NULL)) return 3;
        while (!__atomic_load_n(&namesake_up, __ATOMIC_SEQ_CST)) usleep(1000);
        by_name = 1;
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s copy_voided=%d\n", rep, is(a, "/dev/null"));
        return 0;
    }
    if (!strcmp(c, "namesaketids")) {
        /* The same thread, frozen as the tool now does (by "tids"). */
        int a = exp_fd(7);
        if (a < 0) return 3;
        pthread_t t;
        if (pthread_create(&t, NULL, namesake_main, NULL)) return 3;
        while (!__atomic_load_n(&namesake_up, __ATOMIC_SEQ_CST)) usleep(1000);
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s copy_voided=%d\n", rep, is(a, "/dev/null"));
        return 0;
    }
    if (!strcmp(c, "statdenied")) {
        /* Pass 16: a seccomp filter denies openat relative to a directory
         * fd (procfs task/<tid>/stat, as the frozen check reads it). A
         * thread whose state cannot be read is not frozen, nor gone. */
        int a = exp_fd(7);
        if (a < 0) return 3;
        pthread_t t;
        if (pthread_create(&t, NULL, plain_main, NULL)) return 3;  /* an app thread the freeze misses */
        while (!__atomic_load_n(&skip_tid, __ATOMIC_SEQ_CST)) usleep(1000);
        struct sock_filter f[] = {
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, SYS_openat, 0, 4),
            BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, args[0])),
            BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)AT_FDCWD, 0, 1),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EACCES),
            BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
        };
        struct sock_fprog fp = { 7, f };
        if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER,
                                                          SECCOMP_FILTER_FLAG_TSYNC, &fp))
            return 3;
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s copy_voided=%d\n", rep, is(a, "/dev/null"));
        return 0;
    }
    if (!strcmp(c, "recycle") || !strcmp(c, "recycleup")) {
        /* Pass 17: the app closes H's number and connects to an independent
         * Unix server there: at the keeper's start (recycle), or once it is
         * up (recycleup). The next export goes to nobody but the keeper. */
        int rp, l = srv_up("gs-recycle", &rp), s = -1;
        if (l < 0) return 3;
        pthread_t t;
        /* Above every number open now (the server's, the pipe's; a hole
         * below may be where the export lands). */
        rc_want = above_all();
        if (!strcmp(c, "recycle")) {
            if (pthread_create(&t, NULL, rc_main, NULL)) return 3;
            started_hook = rc_hook;
            int a = exp_fd(7);
            pthread_join(t, NULL);
            started_hook = NULL;
            s = rc_fd;
            if (a < 0 || s < 0) return 3;
        } else {
            int a = exp_fd(7);
            if (a < 0 || strcmp(kst(), "up")) return 3;
            if (syscall(SYS_close_range, (unsigned)rc_want, ~0U, 0)) return 3;
            if ((s = srv_connect("gs-recycle")) < 0) return 3;
            if (exp_fd(7) < 0) return 3;
        }
        close(l);
        char cnt[32];
        int ok = app_hi(s, rp, cnt, sizeof(cnt));
        printf("kstate=%s app_ok=%d server=%s\n", kst(), ok, cnt);
        return 0;
    }
    if (!strcmp(c, "tidsfd")) {
        /* Pass 17: one free fd when the tool asks "tids" (its connection
         * takes it). The reply names the control thread, or is an error:
         * never an "ok" that leaves it out (the tool would freeze it). The
         * asker is a child, its limit set back first. */
        request(getpid(), "tids", -1, rep, sizeof(rep), NULL);
        int p[2];
        if (pipe(p)) return 3;
        struct rlimit fold, few;
        getrlimit(RLIMIT_NOFILE, &fold);
        few = fold;
        int lim = 0;
        while (lim < 4096 && fcntl(lim, F_GETFD) >= 0) lim++;
        few.rlim_cur = (rlim_t)lim + 1;  /* the lowest free number, and no other */
        if (lim == 4096 || setrlimit(RLIMIT_NOFILE, &few)) return 3;
        pid_t parent = getpid(), k = fork();
        if (k < 0) return 3;
        if (!k) {
            char r[512] = "";
            setrlimit(RLIMIT_NOFILE, &fold);
            request(parent, "tids", -1, r, sizeof(r), NULL);
            if (write(p[1], r, strlen(r) + 1) < 0) _exit(4);
            _exit(0);
        }
        int st;
        waitpid(k, &st, 0);
        setrlimit(RLIMIT_NOFILE, &fold);
        close(p[1]);
        ssize_t g = read(p[0], r2, sizeof(r2) - 1);
        r2[g < 0 ? 0 : g] = 0;
        close(p[0]);
        sp(rep); sp(r2);
        printf("roomy=%s tids=%s\n", rep, r2);
        return 0;
    }
    if (!strcmp(c, "sockreuse")) {
        /* Pass 16: a copy of the export at a new number (where a library's
         * own fds would be). A "void" that succeeds leaves none open. */
        int a = exp_fd(7);
        if (a < 0) return 3;
        int n = above_all();
        if (dup2(a, n) != n) return 3;
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s live=%d\n", rep, !is(a, "/dev/null") + !is(n, "/dev/null"));
        return 0;
    }
    if (!strcmp(c, "fdpressure")) {
        /* Pass 16: two free numbers at the first export (the export takes
         * one; the keeper's sockets do not fit), then room again before the
         * checkpoint. A "void" that succeeds leaves no copy open. */
        start_ctl();
        /* One request served: the control thread has started, and its
         * first act (the fault handler's unwinder load, a transient fd)
         * is done before the free numbers are counted. */
        char w[256] = "";
        request(getpid(), "tids", -1, w, sizeof(w), NULL);
        struct rlimit fold, few;
        getrlimit(RLIMIT_NOFILE, &fold);
        few = fold;
        int seen = 0, lim = 0;
        for (int i = 0; i < 4096 && seen < 2; i++) if (fcntl(i, F_GETFD) < 0) seen++, lim = i + 1;
        few.rlim_cur = (rlim_t)lim;
        if (seen < 2 || setrlimit(RLIMIT_NOFILE, &few)) return 3;
        int a = exp_fd(7);
        setrlimit(RLIMIT_NOFILE, &fold);
        if (a < 0) return 3;
        probe_void(r2, sizeof(r2));
        request(getpid(), "quiesce", -1, rep, sizeof(rep), NULL); sp(rep);
        printf("kstate=%s probe=%s quiesce=%s\n", kst(), r2, rep);
        request(getpid(), "resume", -1, rep, sizeof(rep), NULL);
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s live=%d\n", rep, !is(a, "/dev/null"));
        return 0;
    }
    if (!strcmp(c, "nothread")) {
        /* pthread_create fails for the keeper (no thread may be made). */
        struct rlimit old, none = { 0, 0 };
        getrlimit(RLIMIT_NPROC, &old);
        none.rlim_max = old.rlim_max;
        if (setrlimit(RLIMIT_NPROC, &none)) return 3;
        int a = exp_fd(7);
        setrlimit(RLIMIT_NPROC, &old);
        if (a < 0) return 3;
        set_last_id(101);
        request(getpid(), "whose", a, rep, sizeof(rep), NULL); sp(rep);
        probe_void(r2, sizeof(r2));
        printf("kstate=%s shim_dup=%d keepers=%d whose=%s probe=%s\n", kst(), shim_dup(a) >= 0,
               threads_named(GPUSHARE_KEEPER_THREAD), rep, r2);
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s after=%s\n", rep, kst());
        return 0;
    }
    if (!strcmp(c, "nodup")) {
        /* No keeper here, and the dup that stands in for its reference
         * fails (no fd number left): the app's copy cannot be told. */
        /* Wait until the control thread has finished opening its startup
         * files before reserving exactly one free fd for the export. */
        probe_void(rep, sizeof(rep));
        if (strcmp(rep, "ok_not_released")) return 3;
        struct rlimit old, none = { 0, 0 }, few;
        getrlimit(RLIMIT_NPROC, &old);
        none.rlim_max = old.rlim_max;
        getrlimit(RLIMIT_NOFILE, &few);
        struct rlimit fold = few;
        int lo = dup(0);  /* the lowest free number: the export takes it, the dup finds none */
        if (lo < 0) return 3;
        close(lo);
        few.rlim_cur = (rlim_t)lo + 1;
        if (setrlimit(RLIMIT_NPROC, &none) || setrlimit(RLIMIT_NOFILE, &few)) return 3;
        int a = exp_fd(7);
        setrlimit(RLIMIT_NOFILE, &fold);
        setrlimit(RLIMIT_NPROC, &old);
        probe_void(rep, sizeof(rep));
        request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("a=%d n_exps=%d kstate=%s probe=%s quiesce=%s\n", a, n_exps, kst(), rep, r2);
        return 0;
    }
    if (!strcmp(c, "closerange")) {
        /* The app closes every number above its export's, as a
         * close_range sweep would: nothing of the keeper's is there. */
        int n = above_all();
        int a = exp_fd(7);
        if (a < 0) return 3;
        set_last_id(101);
        printf("before=%s\n", kst());
        /* every number from n up but the export's */
        if (a > n && syscall(SYS_close_range, (unsigned)n, (unsigned)a - 1, 0)) return 3;
        if (syscall(SYS_close_range, (unsigned)(a >= n ? a + 1 : n), ~0U, 0)) return 3;
        usleep(300000);
        int before = n_exps, b = exp_fd(8);
        probe_void(rep, sizeof(rep));
        request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("keepers=%d kstate=%s second_kept=%d second_dup=%d probe=%s quiesce=%s\n",
               threads_named(GPUSHARE_KEEPER_THREAD), kst(), n_exps - before, b >= 0 && shim_dup(b) >= 0, rep, r2);
        return 0;
    }
    if (!strcmp(c, "notkeeper")) {
        /* The keeper's tid now names another thread (start time differs):
         * not the keeper; nothing is released. */
        if (exp_fd(7) < 0) return 3;
        set_last_id(101);
#ifndef NO_KSTATE
        keep_st++;
#endif
        probe_void(rep, sizeof(rep));
        printf("kstate=%s probe=%s\n", kst(), rep);
        return 0;
    }
    if (!strcmp(c, "slowdrop")) {
        /* The keeper takes 3 s to answer "drop": "void" fails, and the
         * keeper is not relied on again. */
        int a = exp_fd(7);
        if (a < 0) return 3;
        set_last_id(101);
        printf("before=%s\n", kst());
        void_now(rep, sizeof(rep)); sp(rep);
        sleep(2);
        probe_void(r2, sizeof(r2));
        printf("void=%s kstate=%s probe=%s\n", rep, kst(), r2);
        return 0;
    }
    if (!strcmp(c, "states")) {
        /* none -> up at the first export; up -> none at "void"; a fork
         * child of a broken keeper starts over (none, then up). */
        printf("start=%s\n", kst());
        if (exp_fd(7) < 0) return 3;
        set_last_id(101);
        printf("export=%s\n", kst());
        probe_void(rep, sizeof(rep));
        printf("probe=%s\n", rep);
        void_now(rep, sizeof(rep)); sp(rep);
        printf("void=%s after_void=%s\n", rep, kst());
        if (exp_fd(8) < 0) return 3;
        printf("again=%s\n", kst());
        keep_st++;  /* the keeper's tid now names another thread */
        probe_void(r2, sizeof(r2));
        printf("lost=%s\n", kst());
        int p[2];
        if (pipe(p)) return 3;
        pid_t k = fork();
        if (!k) {
            char o[128];
            const char *s0 = kst();
            int e = exp_fd(9);
            snprintf(o, sizeof(o), "child=%s child_export=%s", s0, e >= 0 ? kst() : "failed");
            if (write(p[1], o, strlen(o) + 1) < 0) _exit(4);
            _exit(0);
        }
        close(p[1]);
        waitpid(k, NULL, 0);
        char o[128] = "";
        if (read(p[0], o, sizeof(o) - 1) < 0) return 4;
        printf("%s parent=%s\n", o, kst());
        return 0;
    }
    if (!strcmp(c, "hungkeeper")) {
        /* The keeper hangs (here: on klmu, which another thread holds) in
         * the middle of a handoff: the export is not its reference, and the
         * keeper is not relied on again. */
        if (exp_fd(7) < 0) return 3;
        set_last_id(101);
        int before = n_exps, held = 0;
#ifndef NO_KSTATE
        pthread_t t;
        pthread_create(&t, NULL, hold_klmu, &held);
        while (!__atomic_load_n(&held, __ATOMIC_SEQ_CST)) usleep(1000);
#endif
        double t0 = secs();
        int b = exp_fd(8);
        double t1 = secs();
#ifndef NO_KSTATE
        __atomic_store_n(&held, 2, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
#endif
        probe_void(rep, sizeof(rep));
        printf("export_secs=%.1f kstate=%s second_kept=%d second_dup=%d probe=%s\n", t1 - t0, kst(),
               n_exps - before, b >= 0 && shim_dup(b) >= 0, rep);
        return 0;
    }
    if (!strcmp(c, "stuckkeeper")) {
        /* The keeper thread alone is stopped (a child ptrace-stops it), so
         * it is the thread it was and its sockets are ours, but it does not
         * answer: the ping's 500 ms bound refuses. */
        if (exp_fd(7) < 0) return 3;
        set_last_id(101);
        int kt = keeper_tid(), p[2], q[2];
        if (!kt || pipe(p) || pipe(q)) return 3;
        prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
        pid_t k = fork();
        if (!k) {
            int st;
            char b = 1;
            if (ptrace(PTRACE_SEIZE, kt, 0, 0) || ptrace(PTRACE_INTERRUPT, kt, 0, 0)) _exit(3);
            waitpid(kt, &st, __WALL);
            if (write(p[1], &b, 1) != 1 || read(q[0], &b, 1) != 1) _exit(4);
            ptrace(PTRACE_DETACH, kt, 0, 0);
            _exit(0);
        }
        char b;
        if (read(p[0], &b, 1) != 1) return 4;
        double t0 = secs();
        probe_void(rep, sizeof(rep));
        double t1 = secs();
        if (write(q[1], &b, 1) != 1) return 4;
        waitpid(k, NULL, 0);
        printf("kstate=%s probe=%s probe_secs=%.1f\n", kst(), rep, t1 - t0);
        return 0;
    }
    if (!strcmp(c, "badnum")) {
        /* A handoff of a number with nothing at it (the app closed it):
         * nothing kept, at once (not after the 2 s wait), and the keeper
         * stays up. */
        if (exp_fd(7) < 0) return 3;
        int x = dup(0);
        if (x < 0) return 3;
        close(x);
        unsigned g = 0;
        int ue = 0;
        double t0 = secs();
        int k = keep_fd(x, 'e', &g, &ue);
        double t1 = secs();
        /* and one with a lower number free (the handoff's socket lands
         * there, and the send fails) */
        int lo = dup(0), hi = dup(0);
        if (lo < 0 || hi < 0 || lo > hi) return 3;
        close(hi), close(lo);
        int k2 = keep_fd(hi, 'e', &g, &ue);
        printf("req=%d req2=%d secs=%.2f kstate=%s\n", k, k2, t1 - t0, kst());
        return 0;
    }
    if (!strcmp(c, "swaptake")) {
        /* The number handed over is another file by the time the keeper
         * checks its copy: refused, never kept as the export's. */
        if (exp_fd(7) < 0) return 3;
        int p[2];
        if (pipe(p)) return 3;
        pthread_t t;
        if (pthread_create(&t, NULL, swap_main, &p[0])) return 3;
        take_armed = 1;
        int before = n_exps, b = exp_fd(8);
        pthread_join(t, NULL);
        printf("fired=%d second=%d kept=%d kstate=%s\n", take_done, b >= 0, n_exps - before, kst());
        return 0;
    }
    if (!strcmp(c, "nopidfd") || !strcmp(c, "nogetfd") || !strcmp(c, "nounshare")) {
        /* No pidfd_getfd (or pidfd_open): the keeper takes each fd over
         * its socket (pass 19). No table of its own (close_range and
         * unshare): it is never started; broken, no dup in the app's table,
         * and the checkpoint is refused (as at 3d7b336b7). */
        int bad = !strcmp(c, "nopidfd") ? deny_two(SYS_pidfd_getfd, SYS_pidfd_open)
                  : !strcmp(c, "nogetfd") ? deny_two(SYS_pidfd_getfd, SYS_pidfd_getfd)
                                          : deny_two(SYS_close_range, SYS_unshare);
        if (bad) return 3;
        int a = exp_fd(7);
        if (a < 0) return 3;
        probe_void(rep, sizeof(rep));
        request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("kstate=%s shim_dup=%d keepers=%d n_exps=%d probe=%s quiesce=%s\n", kst(), shim_dup(a) >= 0,
               threads_named(GPUSHARE_KEEPER_THREAD), n_exps, rep, r2);
        return 0;
    }
    if (!strncmp(c, "mx_", 3)) {
        /* Pass 19 matrix: each seccomp profile, capability set and kernel
         * that captured at 3d7b336b7 still captures; unverified where kcmp
         * is denied. ENOSYS: a kernel without the call. */
        static const int crio[] = { SYS_kcmp }, rtd[] = { SYS_kcmp, SYS_pidfd_getfd },
                         old[] = { SYS_close_range, SYS_pidfd_open, SYS_pidfd_getfd };
        int bad = !strcmp(c, "mx_unconfined") ? 0
                  : !strcmp(c, "mx_crio") ? deny_errno(EPERM, 1, crio)
                  : !strcmp(c, "mx_runtimedefault") ? deny_errno(EPERM, 2, rtd)
                  : !strcmp(c, "mx_oldkernel") ? deny_errno(ENOSYS, 3, old)
                  : !strcmp(c, "mx_oldkernel_crio") ? (deny_errno(ENOSYS, 3, old) || deny_errno(EPERM, 1, crio))
                  : -1;
        if (bad) return 3;
        /* The reply can arrive before the control thread closes its
         * accepted socket. Wait for EOF too: an export can reuse that
         * number between the two snapshots and appear to add no fd. */
        struct sockaddr_un addr;
        int len = sock_addr(getpid(), &addr);
        int ping = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (ping < 0 || connect(ping, (struct sockaddr *)&addr, len) ||
            msg_send(ping, "tids", -1) || msg_recv(ping, r2, sizeof(r2), NULL) ||
            strncmp(r2, "ok tids", 7) || recv(ping, r2, 1, 0) != 0) return 3;
        close(ping);
        r2[0] = 0;
        char was[1024], now[1024];
        for (int i = 0; i < 1024; i++) was[i] = fcntl(i, F_GETFD) >= 0;
        int a = exp_fd(7);
        if (a < 0) return 3;
        int added = 0, other = 0;
        for (int i = 0; i < 1024; i++) {
            now[i] = fcntl(i, F_GETFD) >= 0;
            if (now[i] && !was[i]) added++, other |= i != a;
        }
        int kept = n_krefs;
        set_last_id(101);
        probe_void(rep, sizeof(rep));
        request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
        const char *ks = kst();  /* before "void", which drops the keeper */
        char r3[512] = "";
        void_now(r3, sizeof(r3)); sp(r3);
        printf("kstate=%s export=%d kept=%d added=%d other_added=%d probe=%s quiesce=%s void=%s\n", ks, a >= 0, kept,
               added, other, rep, r2, r3);
        return 0;
    }
    if (!strcmp(c, "rtdflt")) {
        /* The reviewer's probe: containerd/Docker RuntimeDefault without
         * CAP_SYS_PTRACE (kcmp and pidfd_getfd EPERM). */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs)) return 3;
        int a = exp_fd(7);
        if (a < 0) return 3;
        set_last_id(101);
        probe_void(rep, sizeof(rep));
        request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("export=%d probe=%s quiesce=%s kstate=%s\n", a >= 0, rep, r2, kst());
        return 0;
    }
    if (!strcmp(c, "stray_pid") || !strcmp(c, "stray_seq")) {
        /* Socket handoff (pidfd_getfd denied, kcmp works). Before an
         * export, a connection to the keeper's address carrying another
         * file is queued: from another process with the next handoff's
         * generation (stray_pid), or from this one with another one
         * (stray_seq). The keeper takes the export's, not the stray. */
        static const int nrs[] = { SYS_pidfd_getfd };
        if (deny_errno(EPERM, 1, nrs) || exp_fd(7) < 0 || !kaddr_len) return 3;
        int z = open("/dev/zero", O_RDONLY | O_CLOEXEC), sy[2];
        if (z < 0 || pipe(sy)) return 3;
        unsigned long long hid = __atomic_load_n(&khand_gen, __ATOMIC_SEQ_CST) + 1;
        char m[32];
        snprintf(m, sizeof(m), "k %llu", !strcmp(c, "stray_pid") ? hid : hid + 1000);
        pid_t ch = -1;
        int sk = -1;
        struct sockaddr_un ka = kaddr;  /* a fork child's shim forgets the keeper */
        socklen_t kl = kaddr_len;
        if (!strcmp(c, "stray_pid")) {
            ch = fork();
            if (ch < 0) return 3;
            if (!ch) {
                int t = socket(AF_UNIX, SOCK_SEQPACKET, 0);
                char b = connect(t, (struct sockaddr *)&ka, kl) == 0 && msg_send(t, m, z) == 0 ? 'y' : 'n';
                if (write(sy[1], &b, 1) != 1) _exit(1);
                pause();
                _exit(0);
            }
        } else {
            sk = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
            char b = connect(sk, (struct sockaddr *)&kaddr, kaddr_len) == 0 && msg_send(sk, m, z) == 0 ? 'y' : 'n';
            if (write(sy[1], &b, 1) != 1) return 3;
        }
        char b = 0;
        if (read(sy[0], &b, 1) != 1) return 3;
        int before = n_krefs, e = exp_fd(8);
        pthread_mutex_lock(&klmu);
        int zero_kept = 0;
        for (int i = 0; i < n_krefs; i++) zero_kept |= kis(krefs[i].slot, "/dev/zero");
        int kept = n_krefs - before;
        pthread_mutex_unlock(&klmu);
        if (ch > 0) { kill(ch, SIGKILL); waitpid(ch, NULL, 0); }
        if (sk >= 0) close(sk);
        printf("queued=%c export=%d kept=%d zero_kept=%d kstate=%s\n", b, e >= 0, kept, zero_kept, kst());
        return 0;
    }
    if (!strcmp(c, "rdmaclosed")) {
        /* libnvsnap_ibv's failed restore before pass 19: an "open"
         * handover of a verbs file the app already closed, then its
         * "close": nothing to keep, and the keeper stays up. */
        if (exp_fd(7) < 0) return 3;
        int x = dup(0);
        if (x < 0) return 3;
        close(x);
        nvsnap_gpushare_rdma_fd(x, 1);
        nvsnap_gpushare_rdma_fd(x, 0);
        request(getpid(), "quiesce", -1, r2, sizeof(r2), NULL); sp(r2);
        printf("kstate=%s quiesce=%s\n", kst(), r2);
        return 0;
    }
    if (!strcmp(c, "leader")) {
        /* The main thread exits (pthread_exit) before the first export:
         * pidfd_getfd and kcmp on getpid() read the leader's table, which
         * is gone. The export is kept all the same. */
        pthread_t t;
        if (pthread_create(&t, NULL, leader_main, NULL)) return 3;
        pthread_exit(NULL);
    }
    if (!strcmp(c, "dropgiveup")) {
        /* The keeper is busy 5 s over a copy: the handoff (2 s) and then a
         * drop (2 s, never taken) are given up. When it is free it drops
         * both: none of its references is left. */
        if (exp_fd(7) < 0) return 3;
        int sa = -1;
        pthread_mutex_lock(&klmu);
        if (n_krefs == 1) sa = krefs[0].slot;
        pthread_mutex_unlock(&klmu);
        if (sa < 0) return 3;
        unsigned g = __atomic_load_n(&keep_gen, __ATOMIC_SEQ_CST);
        slow_take = 5;
        int b = exp_fd(8);
        keep_drop(sa, g);
        pthread_mutex_lock(&kdmu);
        int queued = n_kdrops == 1 && kdrops[0] == sa && !slow_done;  /* given up while the keeper was busy */
        pthread_mutex_unlock(&kdmu);
        int settled = slow_settled();
        pthread_mutex_lock(&klmu);
        int left = n_krefs;
        pthread_mutex_unlock(&klmu);
        printf("second=%d fired=%d queued=%d settled=%d kstate=%s left=%d\n", b >= 0, slow_fired, queued, settled,
               kst(), left);
        return 0;
    }
    if (!strcmp(c, "stalefds") || !strcmp(c, "stalefds0")) {
        /* Socket handoff. A connection left on the keeper's socket with a
         * stale request number carries two fds (the write end of a pipe,
         * twice). The next drop clears it, closing both: the pipe reads
         * end of file once the app closed its own write end. */
        static const int nrs[] = { SYS_pidfd_getfd };
        if (deny_errno(EPERM, 1, nrs) || exp_fd(7) < 0 || !kaddr_len) return 3;
        int p[2];
        if (pipe(p)) return 3;
        int t = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (t < 0 || connect(t, (struct sockaddr *)&kaddr, kaddr_len)) return 3;
        union { struct cmsghdr h; char b[CMSG_SPACE(sizeof(int) * 2)]; } cb;
        memset(&cb, 0, sizeof(cb));
        char txt[] = "k 999999";
        struct iovec iov = { txt, !strcmp(c, "stalefds0") ? 0 : sizeof(txt) };  /* stalefds0: an empty message */
        struct msghdr m = { .msg_iov = &iov, .msg_iovlen = 1, .msg_control = cb.b, .msg_controllen = sizeof(cb.b) };
        struct cmsghdr *h = CMSG_FIRSTHDR(&m);
        h->cmsg_level = SOL_SOCKET, h->cmsg_type = SCM_RIGHTS, h->cmsg_len = CMSG_LEN(sizeof(int) * 2);
        int two[2] = { p[1], p[1] };
        memcpy(CMSG_DATA(h), two, sizeof(two));
        if (sendmsg(t, &m, 0) < 0) return 3;
        close(t);
        close(p[1]);
        keep_drop(99999, __atomic_load_n(&keep_gen, __ATOMIC_SEQ_CST));  /* a drop of nothing, under kmu */
        fcntl(p[0], F_SETFL, O_NONBLOCK);
        char x;
        ssize_t r = -1;
        for (int i = 0; i < 100 && (r = read(p[0], &x, 1)) < 0; i++) usleep(10000);
        printf("eof=%d kstate=%s\n", r == 0, kst());
        return 0;
    }
    if (!strcmp(c, "kqmuheld")) {
        /* The health ping waits at most its 500 ms for the request lock too. */
        if (exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        pthread_t t;
        if (pthread_create(&t, NULL, kqmu_holder, NULL)) return 3;
        while (!__atomic_load_n(&kh_in, __ATOMIC_SEQ_CST)) usleep(1000);
        char why[256] = "";
        double t0 = secs();
        int h = keeper_health(why, sizeof(why));
        double t1 = secs();
        pthread_join(t, NULL);
        sp(why);
        printf("health=%d secs=%.2f why=%s\n", h != 0, t1 - t0, why);
        return 0;
    }
    if (!strcmp(c, "abandon")) {
        /* The keeper takes 3 s over a copy; its asker gives up at 2 s
         * (broken). The keeper then drops the reference it took for no
         * one: none is left. */
        if (exp_fd(7) < 0) return 3;
        int before = n_krefs;
        slow_take = 1;
        int b = exp_fd(8);
        int fired = __atomic_load_n(&slow_fired, __ATOMIC_SEQ_CST) && !slow_done;  /* taken, copied, not done */
        int settled = slow_settled();
        pthread_mutex_lock(&klmu);
        int after = n_krefs;
        pthread_mutex_unlock(&klmu);
        printf("second=%d kstate=%s left=%d fired=%d settled=%d\n", b >= 0, kst(), after - before, fired, settled);
        return 0;
    }
    if (!strcmp(c, "nofds")) {
        /* The first export adds one number to the app's table: its own. */
        char before[1024] = "", after[1024] = "";
        for (int i = 0; i < 1024; i++) before[i] = fcntl(i, F_GETFD) >= 0;
        int a = exp_fd(7);
        if (a < 0) return 3;
        int extra = 0;
        for (int i = 0; i < 1024; i++) after[i] = fcntl(i, F_GETFD) >= 0, extra += after[i] && !before[i] && i != a;
        printf("kstate=%s extra=%d\n", kst(), extra);
        return 0;
    }
    if (!strcmp(c, "ckrace") || !strcmp(c, "ckmade")) {
        /* RuntimeDefault: no kcmp, no pidfd_getfd; every handoff is over
         * the keeper's socket. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs)) return 3;
        int rp, l = srv_up("gs-ckrace", &rp);
        if (l < 0) return 3;
        int a = exp_fd(7);
        if (a < 0 || strcmp(kst(), "up")) return 3;
        int s = srv_connect("gs-ckrace");
        if (s < 0) return 3;
        race_with = s;
        pthread_t t;
        if (pthread_create(&t, NULL, racer_main, NULL)) return 3;
        int made = !strcmp(c, "ckmade");
        if (made) made_armed = 1; else race_armed = 1;
        int before = n_krefs, b = exp_fd(8);
        int fired = made ? !made_armed : !race_armed;
        made_armed = race_armed = 0;
        __atomic_store_n(&rq_go, 1, __ATOMIC_SEQ_CST);  /* unarmed: the racer puts it at -1, i.e. nowhere */
        pthread_join(t, NULL);
        int at = fired ? rq_at : -1;
        /* the number the app thread put its socket on: still the app's
         * socket? (by inode: kcmp is denied here) */
        struct stat sa_, sb_;
        int still = at < 0 ? -1 : (fstat(at, &sa_) == 0 && fstat(s, &sb_) == 0 && sa_.st_ino == sb_.st_ino &&
                                   sa_.st_dev == sb_.st_dev);
        int kept = n_krefs - before;
        const char *ks = kst();
        if (at >= 0 && at != s && fcntl(at, F_GETFD) >= 0) close(at);
        close(l);
        close(s);
        int fds = 0, msgs = 0;
        for (char ch; read(rp, &ch, 1) == 1;) fds += ch == 'F', msgs += ch == 'M';
        printf("fired=%d in_time=%d put=%d second_export=%d kept=%d app_number_still_its_socket=%d server=%d_%d "
               "kstate=%s\n", fired, fired && rq_in_time, fired && rq_put, b >= 0, kept, still, fds, msgs, ks);
        return 0;
    }
    if (!strncmp(c, "dos", 3)) {
        /* Another process in the pod (a fork child) holds n idle
         * connections to the keeper's address, read from /proc/net/unix as
         * anyone there can (non-blocking: past the backlog they fail). The
         * next exports, under RuntimeDefault. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs) || exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        char name[108] = "", me[32];
        snprintf(me, sizeof(me), ".%d.", getpid());
        FILE *f = fopen("/proc/net/unix", "r");
        for (char ln[512]; f && fgets(ln, sizeof(ln), f);) {
            char *p = strstr(ln, "@nvsnap-gs-keep.");
            if (p && strstr(p, me)) { p[strcspn(p, "\n")] = 0; snprintf(name, sizeof(name), "%s", p + 1); }
        }
        if (f) fclose(f);
        if (!name[0]) return 4;
        /* life: the child reads it until EOF, when this probe closes it or
         * dies (a stalled export the test's timeout kills): never left
         * holding its connections. */
        int n = atoi(c + 3), sy[2], life[2];
        if (n < 1 || pipe(sy) || pipe(life)) return 3;
        pid_t ch = fork();
        if (ch < 0) return 3;
        if (!ch) {
            close(life[1]);
            struct sockaddr_un sa = { .sun_family = AF_UNIX };
            snprintf(sa.sun_path + 1, sizeof(sa.sun_path) - 1, "%s", name);
            socklen_t sl = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + strlen(name));
            /* ok: connected; full: refused with EAGAIN (the backlog is full);
             * other: no socket, or another error */
            int ok = 0, full = 0, other = 0;
            for (int i = 0; i < n; i++) {
                int t = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK, 0);
                if (t < 0) { other++; continue; }
                if (connect(t, (struct sockaddr *)&sa, sl) == 0) ok++;
                else if (errno == EAGAIN) full++, close(t);
                else other++, close(t);
            }
            char b[3] = { (char)(ok > 99 ? 99 : ok), (char)(full > 99 ? 99 : full), (char)(other > 99 ? 99 : other) };
            if (write(sy[1], b, 3) != 3) _exit(1);
            char x;
            while (read(life[0], &x, 1) > 0) {}
            _exit(0);
        }
        close(life[0]);
        char b[3] = { 0, 0, 0 };
        if (read(sy[0], b, 3) != 3) return 3;
        pthread_mutex_lock(&klmu);
        int before = n_krefs;
        pthread_mutex_unlock(&klmu);
        double t0 = secs();
        int e = exp_fd(8), e2 = exp_fd(9);
        double t1 = secs();
        pthread_mutex_lock(&klmu);
        int kept = n_krefs - before;
        pthread_mutex_unlock(&klmu);
        const char *ks = kst();
        char r2x[512] = "";
        request(getpid(), "quiesce", -1, r2x, sizeof(r2x), NULL); sp(r2x);
        close(life[1]);
        waitpid(ch, NULL, 0);
        printf("connected=%d full=%d other=%d export=%d kept=%d secs=%.2f kstate=%s quiesce=%s\n", b[0], b[1], b[2],
               e >= 0 && e2 >= 0, kept, t1 - t0, ks, r2x);
        return 0;
    }
    if (!strcmp(c, "slowflush")) {
        /* Review of #4189 (pass 21, N1): under RuntimeDefault, the app holds
         * a file whose flush blocks when a copy of it is closed (slow_fd,
         * held 3 s at most). Six exports, one after the other; then the
         * flush is let go and one more export. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs) || exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        int pp[2];
        if (pipe(pp) || dup2(pp[0], 900) != 900) return 3;
        slow_fd = 900;
        __atomic_store_n(&slow_hold, 1, __ATOMIC_SEQ_CST);
        double worst = 0;
        char kept[8] = "";
        for (int i = 0; i < 6; i++) {
            pthread_mutex_lock(&klmu);
            int before = n_krefs;
            pthread_mutex_unlock(&klmu);
            double t0 = secs();
            int e = exp_fd(10 + i);
            double d = secs() - t0;
            pthread_mutex_lock(&klmu);
            kept[i] = e < 0 ? 'x' : (char)('0' + n_krefs - before);
            pthread_mutex_unlock(&klmu);
            if (d > worst) worst = d;
        }
        /* a sender reaches its close after its export returned: wait (2 s
         * at most) for the four to be there */
        for (int i = 0; i < 2000 && __atomic_load_n(&slow_blocked, __ATOMIC_SEQ_CST) < 4; i++) usleep(1000);
        int blocked = __atomic_load_n(&slow_blocked, __ATOMIC_SEQ_CST);
        const char *ks = kst();
        char q[512] = "";
        request(getpid(), "quiesce", -1, q, sizeof(q), NULL); sp(q);
        __atomic_store_n(&slow_hold, 0, __ATOMIC_SEQ_CST);
        /* the senders count themselves out after their close (3 s at most) */
        for (int i = 0; i < 3000 && __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST); i++) usleep(1000);
        pthread_mutex_lock(&klmu);
        int before = n_krefs;
        pthread_mutex_unlock(&klmu);
        double t0 = secs();
        int e = exp_fd(30);
        double d2 = secs() - t0;
        pthread_mutex_lock(&klmu);
        int after = e < 0 ? -1 : n_krefs - before;
        pthread_mutex_unlock(&klmu);
        printf("worst=%.2f kept=%s blocked=%d kstate=%s quiesce=%s after=%d after_secs=%.2f kstate2=%s\n", worst, kept,
               blocked, ks, q, after, d2, kst());
        return 0;
    }
    if (!strcmp(c, "cancelgate") || !strcmp(c, "cancelgateunmap")) {
        /* Review of #4189 (pass 21, N0): an app thread is cancelled while
         * its export waits at the closed memory gate. After the gate opens:
         * the export went through, nothing of the gate or the handoff lock
         * is held, the thread was cancelled after. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs) || exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        alarm(20);
        pthread_mutex_lock(&klmu);
        int before = n_krefs;
        pthread_mutex_unlock(&klmu);
        if (gate_close(&mgate, 1000)) return 3;
        pthread_t t;
        if (pthread_create(&t, NULL, cancel_main, strcmp(c, "cancelgate") ? (void *)2 : NULL)) return 3;
        int in = 0;
        for (int i = 0; i < 2000 && !in; i++) {
            pthread_mutex_lock(&gate_mu);
            in = mgate.waiting > 0;
            pthread_mutex_unlock(&gate_mu);
            if (!in) usleep(1000);
        }
        pthread_cancel(t);
        usleep(200000);
        gate_open();  /* a thread cancelled in the gate's wait would hold gate_mu: alarm */
        void *rv = NULL;
        pthread_join(t, &rv);
        int kfree = pthread_mutex_trylock(&kmu) == 0;
        if (kfree) pthread_mutex_unlock(&kmu);
        pthread_mutex_lock(&gate_mu);
        int inflight = mgate.inflight, waiting = mgate.waiting;
        pthread_mutex_unlock(&gate_mu);
        pthread_mutex_lock(&klmu);
        int kept = n_krefs - before;
        pthread_mutex_unlock(&klmu);
        printf("in=%d cancelled=%d exported=%d kmu_free=%d gate_inflight=%d gate_waiting=%d kept=%d kstate=%s\n", in,
               rv == PTHREAD_CANCELED, __atomic_load_n(&cancel_exported, __ATOMIC_SEQ_CST), kfree, inflight, waiting,
               kept, kst());
        return 0;
    }
    if (!strcmp(c, "slowq")) {
        /* Review of #4189 (pass 21): two senders are left closing their
         * copies of the table (slow_fd): quiesce is refused while they
         * are, and answers once they are done. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs) || exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        int pp[2];
        if (pipe(pp) || dup2(pp[0], 900) != 900) return 3;
        slow_fd = 900;
        __atomic_store_n(&slow_hold, 1, __ATOMIC_SEQ_CST);
        int e1 = exp_fd(10), e2 = exp_fd(11);
        for (int i = 0; i < 2000 && __atomic_load_n(&slow_blocked, __ATOMIC_SEQ_CST) < 2; i++) usleep(1000);
        int blocked = __atomic_load_n(&slow_blocked, __ATOMIC_SEQ_CST);
        char q1[512] = "", q2[512] = "";
        request(getpid(), "quiesce", -1, q1, sizeof(q1), NULL); sp(q1);
        __atomic_store_n(&slow_hold, 0, __ATOMIC_SEQ_CST);
        /* the senders count themselves out after their close (3 s at most) */
        for (int i = 0; i < 3000 && __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST); i++) usleep(1000);
        request(getpid(), "quiesce", -1, q2, sizeof(q2), NULL); sp(q2);
        printf("exports=%d blocked=%d quiesce1=%s quiesce2=%s kstate=%s\n", e1 >= 0 && e2 >= 0, blocked, q1, q2, kst());
        return 0;
    }
    if (!strcmp(c, "cancelexp") || !strcmp(c, "cancelrdma")) {
        /* Review of #4189 (pass 21, N0): an app thread is cancelled while it
         * waits in a socket handoff (its sender makes the socket 300 ms
         * late). After: the handoff lock and the memory gate are free, the
         * export kept, the keeper up. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs) || exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        alarm(20);
        pthread_mutex_lock(&klmu);
        int before = n_krefs;
        pthread_mutex_unlock(&klmu);
        __atomic_store_n(&sock_go, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&sock_slow, 1, __ATOMIC_SEQ_CST);
        pthread_t t;
        if (pthread_create(&t, NULL, cancel_main, strcmp(c, "cancelrdma") ? NULL : (void *)1)) return 3;
        for (int i = 0; i < 2000 && !__atomic_load_n(&sock_slow_in, __ATOMIC_SEQ_CST); i++) usleep(500);
        int in = __atomic_load_n(&sock_slow_in, __ATOMIC_SEQ_CST);
        pthread_cancel(t);  /* requested while the sender is held: the asker waits for it */
        __atomic_store_n(&sock_go, 1, __ATOMIC_SEQ_CST);
        void *rv = NULL;
        pthread_join(t, &rv);
        usleep(500000);  /* a sender still running would write now */
        int kfree = pthread_mutex_trylock(&kmu) == 0;
        if (kfree) pthread_mutex_unlock(&kmu);
        pthread_mutex_lock(&gate_mu);
        int inflight = mgate.inflight;
        pthread_mutex_unlock(&gate_mu);
        pthread_mutex_lock(&klmu);
        int kept = n_krefs - before;
        pthread_mutex_unlock(&klmu);
        printf("in=%d cancelled=%d exported=%d kmu_free=%d gate_inflight=%d kept=%d kstate=%s\n", in,
               rv == PTHREAD_CANCELED, __atomic_load_n(&cancel_exported, __ATOMIC_SEQ_CST), kfree, inflight, kept,
               kst());
        return 0;
    }
    if (!strcmp(c, "closefail")) {
        /* Review of #4189 (pass 22): a sender that cannot close its copy
         * of the app's table keeps its slot (the copies may still be
         * open, in a table a checkpoint misses) and the process is not
         * checkpointed from then on; handoffs go on. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs) || exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        pthread_mutex_lock(&klmu);
        int before = n_krefs;
        pthread_mutex_unlock(&klmu);
        /* the first export's sender has closed its table (3 s at most):
         * only the next one meets the fault */
        for (int i = 0; i < 3000 && __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST); i++) usleep(1000);
        __atomic_store_n(&close_fail, 1, __ATOMIC_SEQ_CST);
        int a = exp_fd(9);
        /* its sender has tried both ways to close its table and marked the
         * process (3 s at most) */
        for (int i = 0; i < 3000 && !(__atomic_load_n(&close_failed, __ATOMIC_SEQ_CST) &&
                                      __atomic_load_n(&khand_refused, __ATOMIC_SEQ_CST)); i++)
            usleep(1000);
        __atomic_store_n(&close_fail, 0, __ATOMIC_SEQ_CST);
        int held = __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST);
        int b = exp_fd(10);
        /* the next sender closes its table and frees its own count (3 s at most) */
        for (int i = 0; i < 3000 && __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST) > held; i++) usleep(1000);
        pthread_mutex_lock(&klmu);
        int kept = n_krefs - before;
        pthread_mutex_unlock(&klmu);
        char q[512] = "";
        request(getpid(), "quiesce", -1, q, sizeof(q), NULL); sp(q);
        printf("exports=%d kept=%d held=%d held_after=%d quiesce=%s kstate=%s\n", a >= 0 && b >= 0, kept, held,
               __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST), q, kst());
        return 0;
    }
    if (!strcmp(c, "stalehand")) {
        /* Review of #4189 (pass 22): a handoff whose sender was too late
         * (its asker gave up after 2 s: refused) sends after all; the
         * next handoff must not take its file. Each handoff has its own
         * generation: the keeper takes only the one its asker sent, and
         * counts the late one stale. */
        static const int nrs[] = { SYS_kcmp, SYS_pidfd_getfd };
        if (deny_errno(EPERM, 2, nrs) || exp_fd(7) < 0 || strcmp(kst(), "up")) return 3;
        alarm(20);
        /* before the export: its sender cannot have sent yet, whenever the
         * hook lets it go */
        int sent = __atomic_load_n(&keeper_sends, __ATOMIC_SEQ_CST);
        __atomic_store_n(&sock_go, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&sock_slow, 1, __ATOMIC_SEQ_CST);
        int a = exp_fd(9);  /* its sender is held past the asker's 2 s */
        __atomic_store_n(&sock_go, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 3000 && __atomic_load_n(&keeper_sends, __ATOMIC_SEQ_CST) == sent; i++) usleep(1000);
        int late = __atomic_load_n(&keeper_sends, __ATOMIC_SEQ_CST) > sent;
        usleep(100000);  /* its sender counts itself out */
        pthread_mutex_lock(&klmu);
        int before = n_krefs;
        pthread_mutex_unlock(&klmu);
        int b = exp_fd(10);
        struct stat sa, sb, sk;
        int is_a = 0, is_b = 0, kept = 0;
        pthread_mutex_lock(&klmu);
        kept = n_krefs - before;
        if (kept == 1 && a >= 0 && b >= 0 && !fstat(a, &sa) && !fstat(b, &sb)) {
            char pth[96];
            snprintf(pth, sizeof(pth), "/proc/self/task/%d/fd/%d", (int)__atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST),
                     krefs[n_krefs - 1].slot);
            if (!stat(pth, &sk)) {
                is_a = sk.st_ino == sa.st_ino && sk.st_dev == sa.st_dev;
                is_b = sk.st_ino == sb.st_ino && sk.st_dev == sb.st_dev;
            }
        }
        pthread_mutex_unlock(&klmu);
        char q[512] = "";
        request(getpid(), "quiesce", -1, q, sizeof(q), NULL); sp(q);
        printf("a=%d late=%d b=%d kept=%d is_b=%d is_a=%d stale=%llu quiesce=%s kstate=%s\n", a >= 0, late, b >= 0, kept,
               is_b, is_a, (unsigned long long)__atomic_load_n(&khand_stale, __ATOMIC_SEQ_CST), q, kst());
        return 0;
    }
    if (!strcmp(c, "midhandoff")) {
        if (exp_fd(7) < 0) return 3;
#ifdef GPUSHARE_FD_KEEPER
        int held = 0;
        pthread_t t;
        pthread_create(&t, NULL, hold_kmu, &held);
        while (!__atomic_load_n(&held, __ATOMIC_SEQ_CST)) usleep(1000);
#endif
        void_now(rep, sizeof(rep));
        char *bar = strrchr(rep, '|');
        printf("void_ok=%d void_secs=%s\n", !strncmp(rep, "ok", 2), bar ? bar + 1 : "none");
        return 0;
    }
    return 2;
}
"""

# A fake rank for the tool: answers its control socket from a thread named
# as the library's (left running by the freeze); "void" records whether its
# main thread was frozen. argv: LOG [keeper] [noptrace].
RANK = r"""
import ctypes, os, socket, sys, threading, time
log = open(sys.argv[1], "a")
opts = sys.argv[2:]
libc = ctypes.CDLL(None, use_errno=True)
if "noptrace" not in opts:
    libc.prctl(0x59616d61, ctypes.c_ulong(-1 & 0xffffffffffffffff), 0, 0, 0)  # PR_SET_PTRACER, any
keeper_tid = []
if "keeper" in opts:
    def keep():
        libc.prctl(15, b"nvsnap-gs-keep", 0, 0, 0)
        keeper_tid.append(threading.get_native_id())
        while True:
            time.sleep(1)
    threading.Thread(target=keep, daemon=True).start()
# "namesake": an app thread with the control thread's name; it writes to
# its own pipe while the tool runs, so a freeze that skips it shows.
# "stalestart": "tids" also names it as a keeper, with another start time
# (as a library thread whose tid the app's thread reused would show).
namesake_tid = []
if "namesake" in opts:
    def namesake():
        namesake_tid.append(threading.get_native_id())
        libc.prctl(15, b"nvsnap-gpushare", 0, 0, 0)
        while True:
            time.sleep(0.01)
    threading.Thread(target=namesake, daemon=True).start()
def tids_reply(*roles):  # the shim's "tids": role:tid:start time of the threads it keeps running
    out = []
    for r, t in roles:
        with open("/proc/self/task/%d/stat" % t) as f:
            out.append("%s:%d:%s" % (r, t, f.read().rsplit(")", 1)[1].split()[19]))
    return "ok tids " + " ".join(out)

s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
s.bind("\0nvsnap-gpushare.%d" % os.getpid())
s.listen(16)
def tstate(t):
    try:
        with open("/proc/self/task/%d/stat" % t) as f:
            return f.read().rsplit(")", 1)[1].split()[0]
    except FileNotFoundError:
        return None
released = False
# "lateverbs": NCCL opened its first verbs device after "quiesce" and the
# "void 0" probe, with pidfd_getfd denied: the shim left it unkept
# (test_import_keeper.py, postqrdma), so "release" refuses it, and so do the
# unarmed "void" and every later "quiesce" while it stays open.
UNKEPT = ('err unkept verbs file 7: its handoff to the keeper failed (opened after "quiesce" closed the gates, '
          'when a sender could be stopped by the freeze), so it cannot be told from another file at that number')
late = False
def serve():
    global released, late
    libc.prctl(15, b"nvsnap-gpushare", 0, 0, 0)
    while True:
        c, _ = s.accept()
        cmd = c.recv(4096).rstrip(b"\0").decode()
        verb = cmd.split(" ")[0]
        extra = ""
        if cmd == "tids" and "tidsnoc" in opts:  # as the library with no free fd before pass 17
            rep = "ok tids" + "".join(" " + e for e in tids_reply(*[("k", t) for t in keeper_tid]).split()[2:])
        elif cmd == "tids" and "tidsjunk" in opts:  # a list cut short
            rep = tids_reply(("c", threading.get_native_id())) + " k:"
        elif cmd == "tids":
            rep = tids_reply(("c", threading.get_native_id()), *[("k", t) for t in keeper_tid])
            if "stalestart" in opts and namesake_tid:
                t = namesake_tid[0]
                rep += " k:%d:%d" % (t, int(tids_reply(("k", t)).rsplit(":", 1)[1]) + 1)
        elif "lateverbs" in opts and late and verb in ("void", "quiesce", "release"):
            rep = UNKEPT
        elif "lateverbs" in opts and verb == "release":
            late = True
            rep = UNKEPT
        elif verb == "void" and "novoid" in opts:  # a library without "void"
            rep = "err unknown command"
        elif verb == "void" and "brokenkeeper" in opts:  # its keeper cannot be relied on
            rep = "err keeper broken (see the log): the app's copies of its exports cannot be told"
        elif verb == "void":
            # As the shim: every thread but its own (this one, the keeper)
            # stopped, told by tid.
            own = {threading.get_native_id()} | set(keeper_tid)
            frozen = all(tstate(t) in ("t", None) for t in map(int, os.listdir("/proc/self/task")) if t not in own)
            extra = " frozen=%d" % frozen
            # As the shim: with no release since the last "void" it changes
            # nothing; after one it refuses to void unfrozen.
            rep = "ok 0 fd(s) pointed at /dev/null" if frozen else "err not frozen (thread %d is in state S)" % os.getpid()
            if not frozen and ("notreleased" in opts or not released):
                rep = "ok not released"
            elif frozen:
                released = False
                if "rdmaleft" in opts:  # R2: RDMA the dump cannot take is left at the armed "void"
                    rep = ('err rdma-left: 1 RDMA device file(s) open, 0 mapped, 0 DEVX channel file(s) at "void" '
                           '(opened or mapped after "release" answered); CRIU cannot dump them')
        elif cmd == "quiesce":
            rep = "ok quiesced"
        elif cmd == "poll":
            rep = "ok idle 0"
        elif verb == "release" and "notreleased" in opts:
            # Its own release failed (CodeRabbit #4189, N15): the shim
            # then answers an unfrozen "void" with "ok not released".
            rep = "err release failed (test: notreleased)"
        elif verb in ("release", "load", "fabmap", "remap", "resume", "open", "hold"):
            rep = "ok"
            released = released or verb == "release"
        else:
            rep = "err unknown command"
        log.write("%s%s\n" % (cmd, extra)); log.flush()
        c.send(rep.encode() + b"\0")
        c.close()
threading.Thread(target=serve, daemon=True).start()
print("ready", flush=True)
while True:
    time.sleep(0.05)
"""

# LD_PRELOAD for the probe: the keeper thread is 3 s slow to start (its
# prctl naming it), as one blocked on the loader lock or starved would be.
SLOW_PRCTL = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdarg.h>
#include <string.h>
#include <unistd.h>
#include <sys/prctl.h>
int prctl(int op, ...)
{
    va_list ap;
    va_start(ap, op);
    unsigned long a = va_arg(ap, unsigned long), b = va_arg(ap, unsigned long), c = va_arg(ap, unsigned long),
                  d = va_arg(ap, unsigned long);
    va_end(ap);
    static int (*real)(int, ...);
    if (!real) real = (int (*)(int, ...))dlsym(RTLD_NEXT, "prctl");
    if (op == PR_SET_NAME && a && !strcmp((const char *)a, "nvsnap-gs-keep")) sleep(3);
    return real(op, a, b, c, d);
}
"""

LOCK_OK = "    state = LOCKED;\n    return 0;\n}"
assert TOOL_STUB.count(LOCK_OK) == 1
LOCK_STUB = TOOL_STUB.replace(LOCK_OK, "    if (getenv(\"STUB_LOCK_FAIL\")) return 1;\n" + LOCK_OK)
# STUB_FREEZE_FAIL: the restore thread cannot be named, so every freeze
# fails before it attaches to anything, whatever the host's ptrace policy
# (Yama scope 0 lets a same-uid attach through without PR_SET_PTRACER).
# The tool asks for it only to freeze, and to tell whether a pid is
# SIGSTOPped (a failure reads as not stopped). CodeRabbit #4189, N14.
RTID_OK = "CUresult cuCheckpointProcessGetRestoreThreadId(int pid, int *tid) { (void)pid; *tid = 0; return 0; }"
assert LOCK_STUB.count(RTID_OK) == 1
LOCK_STUB = LOCK_STUB.replace(RTID_OK, RTID_OK.replace("return 0;", "return getenv(\"STUB_FREEZE_FAIL\") ? 1 : 0;"))


class FdIdentity(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        try:
            with open("/proc/sys/kernel/yama/ptrace_scope") as f:
                if int(f.read()) > 1:
                    raise unittest.SkipTest("Yama ptrace_scope above 1: the probe cannot freeze itself")
        except OSError:
            pass
        cls.tmp = tempfile.mkdtemp()
        t = cls.tmp
        for name, text in (("stub.c", STUB), ("probe.c", PROBE), ("tstub.c", LOCK_STUB), ("slow.c", SLOW_PRCTL)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c")],
                       check=True)
        # R2: the fence in "void" counts files under ib/ as RDMA devices.
        os.mkdir(os.path.join(t, "ib"))
        with open(os.path.join(t, "ib", "uverbs0"), "wb") as f:
            f.write(b"\0" * 4096)
        for name, extra in (("probe", []), ("probe-noproc", ['-DGPUSHARE_PROC_SELF="%s/noproc"' % t])):
            subprocess.run(["gcc", "-O2", "-rdynamic", "-I", SRC, "-I", CUDA_INC,
                            '-DGPUSHARE_RDMA_DIR="%s/"' % os.path.join(t, "ib"),
                            '-DGPUSHARE_DEVX_EVENT="anon_inode:[timerfd]"'] + extra + ["-o", os.path.join(t, name),
                           os.path.join(t, "probe.c"), os.path.join(t, "libcuda.so.1"), "-Wl,-rpath," + t, "-ldl",
                           "-lpthread"], check=True)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(t, "libslow.so"), os.path.join(t, "slow.c"),
                        "-ldl"], check=True)
        os.mkdir(os.path.join(t, "tool"))
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(t, "tool", "libcuda.so.1"),
                        os.path.join(t, "tstub.c")], check=True)
        cls.tool = os.path.join(t, "nvsnap-gpu-suspend")
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, "-o", cls.tool,
                        os.path.join(SRC, "nvsnap-gpu-suspend.c"), "-ldl", "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, case, binary="probe", **env):
        p = subprocess.run([os.path.join(self.tmp, binary), case], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, **env))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = dict(kv.split("=", 1) for kv in p.stdout.split() if "=" in kv)
        out["stderr"] = p.stderr
        return out

    def test_t1_closed_reference_and_copy_reused_by_one_file_voids_nothing(self):
        out = self.probe("t1")
        self.assertEqual(out["shim_dups"], "0", "the shim keeps its reference in the app's fd table: %s" % out)
        self.assertEqual(out["pipe_kept"], "1", "a file the app put at the export's numbers was voided: %s" % out)
        self.assertTrue(out["void"].startswith("ok"), out)
        self.assertEqual(out["keepers_left"], "0", "the keeper outlived void: %s" % out)

    def test_t2_reused_reference_number_keeps_the_other_file_and_voids_the_copy(self):
        out = self.probe("t2")
        self.assertEqual(out["unrelated_kept"], "1", out)
        self.assertEqual(out["real_voided"], "1", out)
        self.assertEqual(out["keepers_after_void"], "0", out)

    def test_t3_whose_answers_the_export_it_is(self):
        out = self.probe("t3")
        self.assertEqual(out["whose"], "ok_102", out)

    def test_t4_self_import_records_the_export_it_is(self):
        out = self.probe("t4")
        self.assertEqual(out["key"], "102", out)

    def test_t5_release_of_an_unmapped_export_closes_no_app_number(self):
        out = self.probe("t5")
        self.assertEqual(out["own_kept"], "1", out)

    def test_t7_kcmp_denied_from_the_start_keeps_mains_behaviour(self):
        out = self.probe("t7")
        self.assertEqual(out["copy_voided"], "0", out)        # site 1: nothing voided, no refusal
        self.assertEqual(out["whose"], "err_not_ours", out)   # site 2: unresolved, refused at the importer's quiesce
        self.assertEqual(out["key"], "0", out)                # site 3: no id
        self.assertTrue(out["void"].startswith("ok"), out)
        self.assertIn("fd-identity-unverified", out["void"], out)

    def test_t7b_kcmp_denied_after_it_worked_refuses(self):
        out = self.probe("t7b")
        self.assertEqual(out["copy_voided"], "0", out)
        # The import's copy of its fd (its exporter unproven) goes to the
        # keeper too (test_import_keeper.py), whose kcmp check meets the denial
        # first: the keeper is broken. Either way "void" refuses.
        self.assertTrue(out["void"].startswith("err_fd-identity-unproven") or
                        out["void"].startswith("err_keeper_broken"), out)
        self.assertEqual(out["whose"], "err_unproven", out)
        self.assertEqual(out["key"], "0", out)

    # R2, a merge condition of #4188 with #4189: release's fence runs again
    # as the last step of "void", with the app's threads frozen. A verbs
    # file opened after "release" (with no keeper copy, or handed over with
    # the gates closed), a verbs device first opened between "quiesce" and
    # the freeze (#4189's residual R1), or any RDMA file or mapping left,
    # fails "void" as "err rdma-left: ...": never success. "void" disarms
    # (its voiding is done), and the tool rolls the capture back
    # (test_r2_tool_rolls_back_on_rdma_left_at_void).
    def r1(self, how, binary="probe"):
        return self.probe("r1", binary=binary, R1=how, IBDIR=os.path.join(self.tmp, "ib"))

    def test_r2_void_with_nothing_of_rdma_left_passes(self):
        out = self.r1("none")
        self.assertTrue(out["void"].startswith("ok"), out)
        self.assertEqual(out["armed_after"], "0", out)

    def test_r2_verbs_fd_opened_after_release_with_no_keeper_copy_fails_void(self):
        out = self.r1("open")
        self.assertTrue(out["void"].startswith("err_rdma-left:_1_RDMA_device_file(s)_open,_0_mapped,_0_DEVX_channel_"
                                               "file(s)_at_\"void\""), out)
        self.assertEqual(out["armed_after"], "0", out)  # voided: the rollback needs no second "void"
        self.assertEqual(out["doomed"], "0", out)  # NCCL's verbs were not fenced: they run again

    def test_r2_verbs_fd_in_a_threads_own_file_table_fails_void(self):
        # External review 2026-12-14 (P2): the fence read only the
        # process's table (/proc/self/fd); a thread's own table
        # (/proc/self/task/<tid>/fd) holding a verbs file passed "void".
        for how in ("private", "closerange"):
            with self.subTest(how=how):
                out = self.r1(how)
                self.assertEqual(out["main_sees"], "0", out)  # only the thread's table holds it
                self.assertTrue(out["void"].startswith("err_rdma-left:_1_RDMA_device_file(s)_open"), out)
                self.assertEqual(out["armed_after"], "0", out)

    def test_r2_verbs_fd_handed_over_with_the_gates_closed_fails_void(self):
        # #4189's J2 fix: libnvsnap_ibv's handover of a verbs file opened
        # once "quiesce" closed the gates starts no sender (KU_GATED, unkept)
        # where pidfd_getfd is denied; with it, the keeper takes a copy.
        # Either way the file is open at "void": a failure, never ok.
        out = self.r1("handed")
        self.assertTrue(out["void"].startswith("err_rdma-left:_1_RDMA_device_file(s)_open"), out)

    def test_rdma_scan_ignores_a_vanished_task_even_if_close_sets_eperm(self):
        out = self.probe("taskgone")
        self.assertEqual((out["closed"], out["rc"]), ("1", "0"), out)

    def test_rdma_scan_refuses_an_io_failure_even_if_close_sets_enoent(self):
        out = self.probe("taskio")
        self.assertEqual((out["closed"], out["rc"], out["io_error"]), ("1", "-1", "1"), out)

    def test_r2_rdma_mapping_left_after_its_file_closed_fails_void(self):
        out = self.r1("map")
        self.assertTrue(out["void"].startswith("err_rdma-left:_0_RDMA_device_file(s)_open,_1_mapped,_0_DEVX_channel_"
                                               "file(s)_at_\"void\""), out)

    def test_r2_devx_channel_left_fails_void(self):
        # Release's fence counts DEVX channel files but does not refuse on
        # them (UCX drops them with its contexts); none may be left for the
        # dump: "void" fails on one.
        out = self.r1("devx")
        self.assertTrue(out["void"].startswith("err_rdma-left:_0_RDMA_device_file(s)_open,_0_mapped,_1_DEVX_channel_"
                                               "file(s)"), out)

    def test_r2_late_rdma_with_nccls_verbs_released_fails_void_without_a_doom(self):
        # #4188 review P2-1: "release" succeeded, so the tool's rollback
        # ("load") re-creates NCCL's queue pairs; the fence fails the
        # capture and condemns nothing (test_ibv.py runs the rank again).
        out = self.r1("nccl")
        self.assertTrue(out["void"].startswith("err_rdma-left:_1_RDMA_device_file(s)_open"), out)
        self.assertNotIn("cannot_run_again", out["void"], out)
        self.assertEqual(out["doomed"], "0", out)

    def test_r2_fence_that_cannot_read_the_fd_table_fails_void(self):
        # The scan cannot look (no such /proc: probe-noproc): RDMA left is
        # not known to be none, so never ok.
        out = self.r1("none", binary="probe-noproc")
        self.assertTrue(out["void"].startswith("err_rdma-left:_cannot_read_this_process's_open_files"), out)

    def test_r2_frozen_fence_takes_no_lock_and_allocates_nothing(self):
        # Frozen app threads may hold the allocator's lock, stdio's or the
        # shim's: the fence in "void" and what it calls use none of them.
        with open(os.path.join(SRC, "gpushare.c")) as f:
            src = f.read()
        bad = re.compile(r"\b(malloc|calloc|realloc|free|fopen|fclose|fgets|opendir|readdir|closedir|strerror|logf_|"
                         r"slock|lock_ctl|pthread_mutex_lock|pthread_cond_wait|PUSH|RESERVE|rdma_all|rdma_scan)\s*\(")
        for fn in ("rdma_frozen_one", "rdma_frozen_maps", "rdma_fence_frozen", "each_entry"):
            m = re.search(r"\n(?:static )?[^\n;]*\b%s\([^\n]*\)\n\{\n(.*?)\n\}\n" % fn, src, re.S)
            self.assertIsNotNone(m, fn)
            self.assertIsNone(bad.search(m.group(1)), "%s: %s" % (fn, bad.search(m.group(1))))
        # and it is the last step of the armed "void", after the keeper exits
        body = re.search(r"\nstatic void do_void\(char \*reply, size_t n, const char \*arg\)\n\{\n(.*?)\n\}\n", src,
                         re.S).group(1)
        i, k, d = body.find("rdma_fence_frozen("), body.find("KQ_EXIT"), body.find("void_armed, 0")
        self.assertTrue(0 <= k < i < d, (k, i, d))

    def test_t8_void_with_app_threads_running_is_refused(self):
        out = self.probe("t8")
        self.assertTrue(out["void"].startswith("err_not_frozen"), out)

    def test_fork_child_does_not_inherit_a_refused_handoff(self):
        out = self.probe("forkrefused")
        self.assertEqual(out["child_health"], "0", out)
        self.assertEqual(out["parent_health"], "-1", out)
        self.assertTrue(out["parent_why"].startswith("handoff_refused"), out)

    def test_t11_fork_child_never_answers_with_the_parents_identities(self):
        out = self.probe("t11")
        self.assertEqual(out["child_whose"], "err_not_ours", out)
        self.assertEqual(out["child_self"], "0", out)
        self.assertEqual(out["child_own"], "ok_202", out)
        self.assertEqual(out["parent_whose"], "ok_101", out)

    def test_keeper_blocks_signals_and_never_takes_the_apps(self):
        out = self.probe("hygiene")
        self.assertEqual(out["keeper"], "1", out)
        self.assertEqual(out["sigblk"], out["full"], "the keeper does not block every signal: %s" % out)
        self.assertEqual(out["landed"], "20", out)
        self.assertEqual(out["on_keeper"], "0", out)

    # The keeper's states (none, up, broken): review of #4181. Pass 18: a
    # keeper that cannot start is broken, and nothing stands in for it in
    # the app's fd table (no dup): the checkpoint is refused.

    def test_keeper_slow_to_start_is_broken_and_never_writes_to_the_apps_numbers(self):
        out = self.probe("slowkeeper", LD_PRELOAD=os.path.join(self.tmp, "libslow.so"))
        self.assertLess(float(out["export_secs"]), 2.8, out)
        self.assertEqual(out["kstate"], "broken", out)
        self.assertEqual(out["shim_dup"], "0", "a dup in the app's table stands in for the keeper: %s" % out)
        self.assertEqual(out["stray_writes"], "0", "the late keeper wrote to the app's sockets: %s" % out)
        self.assertEqual(out["keepers"], "0", "the late keeper stayed: %s" % out)
        self.assertEqual(out["eof"], "1", "the late keeper kept copies of the app's sockets: %s" % out)
        self.assertTrue(out["probe"].startswith("err_keeper_broken"), out)
        self.assertTrue(out["void"].startswith("err_keeper_broken"), out)
        self.assertEqual(out["after"], "broken", out)

    def test_keeper_ready_after_its_creator_gave_up_exits_and_changes_nothing(self):
        out = self.probe("latekeeper", LATE_KEEPER="1")
        self.assertLess(float(out["export_secs"]), 2.8, out)
        self.assertEqual(out["kstate"], "broken", out)
        self.assertEqual(out["later"], "broken", out)
        self.assertEqual(out["keepers"], "0", out)

    def test_no_keeper_thread_is_broken_and_refuses_the_checkpoint(self):
        # No keeper must never mean an export whose copies cannot be proven:
        # no dup is kept in the app's table, and the checkpoint is refused
        # before any release (the probe), and at "void" itself.
        out = self.probe("nothread")
        self.assertEqual(out["kstate"], "broken", out)
        self.assertEqual(out["shim_dup"], "0", out)
        self.assertEqual(out["keepers"], "0", out)
        self.assertTrue(out["probe"].startswith("err_keeper_broken"), out)
        self.assertTrue(out["void"].startswith("err_keeper_broken"), out)
        self.assertEqual(out["after"], "broken", out)

    # Pass 16 (#4181): "void" succeeds only when every reference it replaces
    # is proven the export's at the point of use and the app is proven
    # frozen; anything unproven refuses.

    def test_app_thread_with_the_control_threads_name_is_not_taken_for_it(self):
        out = self.probe("namesake")
        self.assertTrue(out["void"].startswith("err_not_frozen_(thread_"), out)
        self.assertEqual(out["copy_voided"], "0", out)

    def test_app_thread_with_the_control_threads_name_is_frozen_by_tid(self):
        out = self.probe("namesaketids")
        self.assertTrue(out["void"].startswith("ok_1_fd(s)"), out)
        self.assertEqual(out["copy_voided"], "1", out)

    def test_thread_whose_state_cannot_be_read_is_not_frozen(self):
        out = self.probe("statdenied")
        self.assertTrue(out["void"].startswith("err_not_frozen_(thread_"), out)
        self.assertIn("state_?)", out["void"], out)
        self.assertEqual(out["copy_voided"], "0", out)

    def test_export_copy_on_the_handoff_sockets_number_is_never_left_open(self):
        out = self.probe("sockreuse")
        if out["void"].startswith("ok"):
            self.assertEqual(out["live"], "0", out)
        else:
            self.assertTrue(out["void"].startswith("err_keeper"), out)

    def test_handoff_socket_number_recycled_to_another_server_gets_no_export(self):
        # Pass 17/18: every number above those open before the export is
        # closed and a connection to an independent Unix server takes one,
        # while the keeper starts (the first export) or once it is up. The
        # server receives nothing from the library (no export, no message: its one
        # message is the app's "hi"), the app's socket still works, and the
        # keeper, with nothing in the app's table, is still up.
        for case in ("recycle", "recycleup"):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["server"], "0_1", out)
                self.assertEqual(out["app_ok"], "1", out)
                self.assertEqual(out["kstate"], "up", out)

    def test_socket_put_on_a_number_between_check_and_send_gets_no_export(self):
        # Review of #4189 (pass 18 ckrace, re-aimed in pass 20): under
        # RuntimeDefault an app thread puts its own socket on the number
        # the library sends the export over, as it sends. The hook fires;
        # the app's server gets nothing; the export is kept.
        out = self.probe("ckrace")
        self.assertEqual(out["fired"], "1", "the handoff socket was never sent on: %s" % out)
        self.assertEqual((out["in_time"], out["put"]), ("1", "1"), "the racer missed the window: %s" % out)
        self.assertEqual(out["server"], "0_0", "the export reached the app's socket: %s" % out)
        self.assertEqual(out["app_number_still_its_socket"], "1", "the library closed the app's number: %s" % out)
        self.assertEqual((out["second_export"], out["kept"], out["kstate"]), ("1", "1", "up"), out)

    def test_socket_put_on_a_number_as_it_is_made_gets_nothing_and_stays_open(self):
        # Review of #4189 (pass 18 ckmade, re-aimed in pass 20): the same,
        # as the library makes the socket. Nothing is sent to the app's
        # socket and the library does not close its number.
        out = self.probe("ckmade")
        self.assertEqual(out["fired"], "1", "no handoff socket was made: %s" % out)
        self.assertEqual((out["in_time"], out["put"]), ("1", "1"), "the racer missed the window: %s" % out)
        self.assertEqual(out["server"], "0_0", "the export reached the app's socket: %s" % out)
        self.assertEqual(out["app_number_still_its_socket"], "1", "the library closed the app's number: %s" % out)
        self.assertEqual((out["second_export"], out["kept"], out["kstate"]), ("1", "1", "up"), out)

    def test_idle_connections_of_another_process_never_break_the_keeper(self):
        # Review of #4189 (pass 20, P2-2): another process holds 1, 2 or 32
        # idle connections to the keeper's address (32: past the backlog).
        # The next exports are kept at once; the keeper stays up.
        # 1 and 2 all connect; 32 fills the backlog (EAGAIN past it). Both
        # exports gain a keeper reference.
        for n in (1, 2, 32):
            with self.subTest(n=n):
                out = self.probe("dos%d" % n)
                self.assertEqual(out["other"], "0", "socket or connect failed for another reason: %s" % out)
                if n < 32:
                    self.assertEqual(out["connected"], str(n), out)
                else:
                    self.assertNotEqual(out["full"], "0", "the backlog never filled: %s" % out)
                self.assertEqual((out["export"], out["kept"], out["kstate"]), ("1", "2", "up"), out)
                self.assertLess(float(out["secs"]), 0.5, "the export waited on another process: %s" % out)
                self.assertTrue(out["quiesce"].startswith("ok"), out)

    def test_handoff_never_waits_on_closing_a_copy_of_the_apps_files(self):
        # Review of #4189 (pass 21, N1): the socket handoff's sender has a
        # copy of the app's fd table; closing a copy of a file whose flush
        # blocks (FUSE, NFS) never holds the export. Four senders may be
        # left closing; the next handoffs are refused at once (capture
        # refused, the keeper up); once they finish, handoffs work again.
        # A refused handoff leaves only its export unkept (review of
        # 35c526d73, F3): see test_import_keeper.py, "burst".
        out = self.probe("slowflush")
        self.assertLess(float(out["worst"]), 0.5, "an export waited on a sender's close: %s" % out)
        self.assertEqual(out["kept"], "111100", "four kept, then refused: %s" % out)
        self.assertEqual((out["blocked"], out["kstate"]), ("4", "up"), out)
        self.assertTrue(out["quiesce"].startswith("err_busy_(keeper:_4_handoff_senders"), out)
        self.assertEqual((out["after"], out["kstate2"]), ("1", "up"), "handoffs did not recover: %s" % out)
        self.assertLess(float(out["after_secs"]), 0.5, out)

    def test_cancelled_app_thread_at_the_closed_memory_gate_leaves_nothing_held(self):
        # Review of #4189 (pass 21, N0): cancelled while its export waits
        # at the closed memory gate, the thread goes through once it opens
        # and is cancelled after; the gate's lock and counts are whole.
        # The same for another wrapper in the gate (cuMemUnmap).
        for case, kept in (("cancelgate", "1"), ("cancelgateunmap", "0")):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["in"], "1", "the call never waited at the gate: %s" % out)
                self.assertEqual((out["kmu_free"], out["gate_inflight"], out["gate_waiting"]), ("1", "0", "0"), out)
                self.assertEqual((out["exported"], out["kept"], out["kstate"], out["cancelled"]),
                                 ("1", kept, "up", "1"), out)

    def test_senders_still_closing_hold_off_the_checkpoint_until_done(self):
        # Review of #4189 (pass 21): a sender still closing its copy of the
        # app's table holds the app's files in a table a checkpoint would
        # miss: quiesce waits for it (2 s at most), then answers busy in
        # the form the tool retries ("err busy (keeper: ...)"; review of
        # 118d552af, G2), and answers ok after.
        out = self.probe("slowq")
        self.assertEqual((out["exports"], out["blocked"], out["kstate"]), ("1", "2", "up"), out)
        self.assertTrue(out["quiesce1"].startswith("err_busy_(keeper:_2_handoff_senders"), out)
        self.assertTrue(out["quiesce2"].startswith("ok"), out)

    def test_a_sender_that_cannot_close_its_table_keeps_its_slot_and_refuses_capture(self):
        # Review of #4189 (pass 22): a sender's slot is freed only once its
        # copy of the app's table is closed. One that cannot close it keeps
        # its slot and the process is not checkpointed (refused); later
        # handoffs go on, each freeing its own slot.
        out = self.probe("closefail")
        self.assertEqual((out["exports"], out["kept"], out["kstate"]), ("1", "2", "up"), out)
        self.assertEqual((out["held"], out["held_after"]), ("1", "1"), "a slot was freed with its table open: %s" % out)
        self.assertTrue(out["quiesce"].startswith("err_keeper_handoff_refused_(a_handoff's_sender_could_not_close"), out)

    def test_a_late_handoff_is_never_taken_for_the_next_one(self):
        # Review of #4189 (pass 22): a handoff given up after 2 s (refused)
        # whose sender then sends after all: the next handoff keeps its own
        # file, not the late one's, and the late one is counted stale. The
        # refused one is unkept: it keeps the process from being
        # checkpointed while it lives, naming it.
        out = self.probe("stalehand")
        self.assertEqual((out["a"], out["late"], out["b"], out["kstate"]), ("1", "1", "1", "up"), out)
        self.assertEqual((out["kept"], out["is_b"], out["is_a"]), ("1", "1", "0"),
                         "the next handoff took the late one's file: %s" % out)
        self.assertEqual(out["stale"], "1", out)
        self.assertTrue(out["quiesce"].startswith("err_unkept_export_(handle_9)"), out)
        self.assertIn("did_not_answer_within_2_s", out["quiesce"], out)

    def test_cancelled_app_thread_in_a_handoff_leaves_nothing_held(self):
        # Review of #4189 (pass 21, N0): an app thread cancelled while it
        # waits for its handoff's sender finishes the handoff first: the
        # handoff lock and the memory gate are free, the export is kept,
        # the keeper is up; the thread is cancelled after.
        # The same for a verbs file libnvsnap_ibv hands over.
        for case in ("cancelexp", "cancelrdma"):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["in"], "1", "the sender never reached its socket: %s" % out)
                self.assertEqual((out["kmu_free"], out["gate_inflight"]), ("1", "0"), "left held: %s" % out)
                self.assertEqual((out["exported"], out["kept"], out["kstate"]), ("1", "1", "up"), out)
                self.assertEqual(out["cancelled"], "1", out)

    def test_no_pidfd_getfd_keeps_over_the_socket_and_no_own_table_never_starts_a_keeper(self):
        # Without pidfd_getfd (or pidfd_open) the keeper takes each fd over
        # its socket: up, kept, no dup in the app's table (pass 19).
        for case in ("nopidfd", "nogetfd"):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["kstate"], "up", out)
                self.assertEqual(out["shim_dup"], "0", out)
                self.assertEqual(out["keepers"], "1", out)
                self.assertEqual(out["n_exps"], "1", out)
                self.assertTrue(out["probe"].startswith("ok_not_released"), out)
                self.assertFalse(out["quiesce"].startswith("err"), out)
        # Without a table of its own (close_range and unshare denied) there
        # is no keeper and no fallback to the app's table: broken, no dup,
        # refused (3d7b336b7 refused this too: KS_DOWN).
        for case in ("nounshare",):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["kstate"], "broken", out)
                self.assertEqual(out["shim_dup"], "0", out)
                self.assertEqual(out["keepers"], "0", out)
                self.assertEqual(out["n_exps"], "0", out)
                self.assertTrue(out["probe"].startswith("err_keeper_broken"), out)
                self.assertTrue(out["quiesce"].startswith("err_keeper_broken"), out)

    def test_number_swapped_before_the_keepers_check_is_not_kept(self):
        # Pass 18: where kcmp works, the keeper's copy is checked against
        # the number handed over; another file there is refused (broken).
        out = self.probe("swaptake")
        self.assertEqual(out["fired"], "1", out)
        self.assertEqual(out["kept"], "0", out)
        self.assertEqual(out["kstate"], "broken", out)

    def test_keeper_leaves_nothing_in_the_apps_fd_table(self):
        # Pass 18: the first export (which starts the keeper) adds only the
        # export's own number to the app's table.
        out = self.probe("nofds")
        self.assertEqual(out["kstate"], "up", out)
        self.assertEqual(out["extra"], "0", out)

    def test_one_free_fd_at_tids_never_leaves_the_control_thread_out(self):
        # Pass 17: with one free fd (the tool's connection takes it) the
        # library cannot read its threads' start times. Its reply is an
        # error, never an "ok" that leaves the control thread out (the tool
        # would freeze it, and every later request would hang).
        out = self.probe("tidsfd")
        self.assertRegex(out["roomy"], r"^ok_tids_c:[0-9]+:[0-9]+", out)
        self.assertTrue(out["tids"].startswith("err") or "_c:" in out["tids"], out)
        self.assertNotEqual(out["tids"], "ok_tids", out)

    def test_descriptor_pressure_at_the_first_export_still_keeps_it(self):
        # Pass 18: the keeper's table is its own, so two free numbers in the
        # app's table are enough: the export is kept and later voided.
        out = self.probe("fdpressure")
        self.assertEqual(out["kstate"], "up", out)
        self.assertFalse(out["probe"].startswith("err"), out)
        self.assertFalse(out["quiesce"].startswith("err_keeper"), out)
        self.assertTrue(out["void"].startswith("ok"), out)
        self.assertEqual(out["live"], "0", out)

    def test_tool_freezes_an_app_thread_with_the_library_name(self):
        pid, log = self.rank("namesake")
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        voids = self.after_release(self.cmds(log))
        self.assertTrue(voids and voids[0].endswith("frozen=1"), self.cmds(log))

    def test_tool_freezes_a_thread_the_library_names_with_another_start_time(self):
        # A tid alone is not a thread: one the library named that exited and
        # whose number the app's thread took has another start time.
        pid, log = self.rank("namesake", "stalestart")
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        voids = self.after_release(self.cmds(log))
        self.assertTrue(voids and voids[0].endswith("frozen=1"), self.cmds(log))

    def test_tool_resume_refuses_an_app_thread_with_the_library_name(self):
        pid, log = self.rank("namesake")
        os.kill(pid, signal.SIGSTOP)
        self.addCleanup(os.kill, pid, signal.SIGCONT)
        p = subprocess.run([self.tool, "--timeout-ms", "10000", "resume", str(pid)], capture_output=True, text=True,
                           timeout=60, env=dict(os.environ, LD_LIBRARY_PATH=os.path.join(self.tmp, "tool")))
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("carries libnvsnap_gpushare's name but is not one of its threads", out)

    def test_no_keeper_and_no_dup_is_broken_and_refuses(self):
        out = self.probe("nodup")
        self.assertNotEqual(out["a"], "-1", "the export itself failed: %s" % out)
        self.assertEqual(out["kstate"], "broken", out)
        self.assertTrue(out["probe"].startswith("err_keeper_broken"), out)
        self.assertTrue(out["quiesce"].startswith("err_keeper_broken"), out)

    def test_app_closing_every_number_leaves_the_keeper_whole(self):
        # Pass 18: nothing of the keeper's is in the app's table, so a
        # close_range sweep by the app takes nothing from it.
        out = self.probe("closerange")
        self.assertEqual(out["before"], "up", out)
        self.assertEqual(out["keepers"], "1", out)
        self.assertEqual(out["kstate"], "up", out)
        self.assertEqual(out["second_kept"], "1", out)
        self.assertEqual(out["second_dup"], "0", out)
        self.assertFalse(out["probe"].startswith("err"), out)
        self.assertFalse(out["quiesce"].startswith("err_keeper"), out)

    def test_keeper_tid_with_another_start_time_is_not_the_keeper(self):
        out = self.probe("notkeeper")
        self.assertEqual(out["kstate"], "broken", out)
        self.assertTrue(out["probe"].startswith("err_keeper_unhealthy_(the_keeper_thread_is_gone)"), out)

    def test_keeper_slow_to_drop_fails_void_and_stays_broken(self):
        out = self.probe("slowdrop", SLOW_DROP="1")
        self.assertEqual(out["before"], "up", out)
        self.assertTrue(out["void"].startswith("err_keeper"), out)
        self.assertEqual(out["kstate"], "broken", out)
        self.assertTrue(out["probe"].startswith("err_keeper_broken"), out)

    def test_keeper_state_transitions(self):
        out = self.probe("states")
        self.assertEqual(out["start"], "none", out)
        self.assertEqual(out["export"], "up", out)
        self.assertEqual(out["probe"], "ok_not_released", out)
        self.assertTrue(out["void"].startswith("ok"), out)
        self.assertEqual(out["after_void"], "none", out)
        self.assertEqual(out["again"], "up", out)
        self.assertEqual(out["lost"], "broken", out)
        self.assertEqual(out["child"], "none", out)
        self.assertEqual(out["child_export"], "up", out)
        self.assertEqual(out["parent"], "broken", out)

    def test_keeper_hung_in_a_handoff_is_broken_and_refuses(self):
        out = self.probe("hungkeeper")
        self.assertLess(float(out["export_secs"]), 3.0, out)
        self.assertEqual(out["kstate"], "broken", out)
        self.assertEqual(out["second_kept"], "0", out)
        self.assertEqual(out["second_dup"], "0", out)
        self.assertTrue(out["probe"].startswith("err_keeper_broken"), out)

    def test_keeper_that_does_not_answer_a_ping_is_broken(self):
        out = self.probe("stuckkeeper")
        self.assertTrue(out["probe"].startswith("err_keeper_unhealthy_(no_pong_within_500_ms)"), out)
        self.assertLess(float(out["probe_secs"]), 1.5, out)
        self.assertEqual(out["kstate"], "broken", out)

    def test_handoff_of_a_closed_number_fails_at_once(self):
        out = self.probe("badnum")
        self.assertEqual(out["req"], "-1", out)
        self.assertEqual(out["req2"], "-1", out)
        self.assertLess(float(out["secs"]), 0.5, out)
        self.assertEqual(out["kstate"], "up", out)  # the app's own close: not the keeper's failure

    def test_every_profile_and_kernel_that_captured_still_captures(self):
        # Pass 19 (P1): unconfined; CRI-O (kcmp denied); containerd/Docker
        # RuntimeDefault without CAP_SYS_PTRACE (kcmp and pidfd_getfd
        # denied); a kernel without close_range, pidfd_open and pidfd_getfd
        # (ENOSYS), with and without kcmp. Every row keeps its export in the
        # keeper (never in the app's table) and captures; unverified exactly
        # where kcmp is denied.
        rows = {"mx_unconfined": False, "mx_crio": True, "mx_runtimedefault": True, "mx_oldkernel": False,
                "mx_oldkernel_crio": True}
        for case, unverified in rows.items():
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["kstate"], "up", out)
                self.assertEqual(out["export"], "1", out)
                self.assertEqual(out["kept"], "1", out)
                self.assertEqual((out["added"], out["other_added"]), ("1", "0"), out)  # the export alone
                self.assertTrue(out["probe"].startswith("ok_not_released"), out)
                self.assertFalse(out["quiesce"].startswith("err"), out)
                self.assertTrue(out["void"].startswith("ok"), out)
                self.assertEqual("fd-identity-unverified" in out["void"], unverified, out)

    def test_runtimedefault_without_sys_ptrace_still_captures(self):
        # The reviewer's probe (pass 19): at 1bb427b95 this was broken.
        out = self.probe("rtdflt")
        self.assertEqual(out["export"], "1", out)
        self.assertEqual(out["kstate"], "up", out)
        self.assertFalse(out["probe"].startswith("err_keeper_broken"), out)
        self.assertFalse(out["quiesce"].startswith("err_keeper_broken"), out)

    def test_stray_connection_to_the_keeper_is_never_kept(self):
        # Socket handoff: a queued connection from another process (with
        # the right request number) or with a stale number is discarded;
        # the export's own is kept.
        for case in ("stray_pid", "stray_seq"):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["queued"], "y", out)
                self.assertEqual(out["export"], "1", out)
                self.assertEqual(out["kept"], "1", out)
                self.assertEqual(out["zero_kept"], "0", out)
                self.assertEqual(out["kstate"], "up", out)

    def test_rdma_open_handover_of_a_closed_number_keeps_the_keeper_up(self):
        out = self.probe("rdmaclosed")
        self.assertEqual(out["kstate"], "up", out)
        self.assertFalse(out["quiesce"].startswith("err_keeper"), out)

    def test_export_after_the_main_thread_exited_is_kept(self):
        out = self.probe("leader")
        self.assertEqual(out["export"], "1", out)
        self.assertEqual(out["kept"], "1", out)
        self.assertEqual(out["kstate"], "up", out)
        self.assertTrue(out["probe"].startswith("ok_not_released"), out)
        self.assertFalse(out["quiesce"].startswith("err"), out)

    def test_drop_given_up_before_the_keeper_took_it_is_done_later(self):
        out = self.probe("dropgiveup")
        self.assertEqual(out["fired"], "1", out)
        self.assertEqual(out["queued"], "1", out)
        self.assertEqual(out["settled"], "1", out)
        self.assertEqual(out["kstate"], "broken", out)
        self.assertEqual(out["left"], "0", out)

    def test_stale_connection_on_the_keepers_socket_is_cleared_with_every_fd(self):
        for case in ("stalefds", "stalefds0"):  # stalefds0: the fds come with an empty message
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual(out["eof"], "1", out)
                self.assertEqual(out["kstate"], "up", out)

    def test_health_ping_is_bounded_while_the_request_lock_is_held(self):
        out = self.probe("kqmuheld")
        self.assertEqual(out["health"], "1", out)
        self.assertIn("no_pong", out["why"], out)
        self.assertLess(float(out["secs"]), 1.5, out)

    def test_reference_taken_for_a_handoff_given_up_is_dropped(self):
        out = self.probe("abandon")
        self.assertEqual(out["kstate"], "broken", out)
        self.assertEqual(out["fired"], "1", out)
        self.assertEqual(out["settled"], "1", out)
        self.assertEqual(out["left"], "0", out)

    def test_handoff_stopped_half_way_does_not_hold_void(self):
        out = self.probe("midhandoff")
        self.assertEqual(out["void_ok"], "1", out)
        self.assertLess(float(out["void_secs"]), 2.0, out)

    # The tool.

    def rank(self, *opts):
        d = tempfile.mkdtemp(dir=self.tmp)
        log = os.path.join(d, "rank.log")
        p = subprocess.Popen([sys.executable, "-I", "-c", RANK, log, *opts], stdout=subprocess.PIPE, text=True)
        if p.stdout.readline().strip() != "ready":
            p.kill()
            raise RuntimeError("fake rank did not start")
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p.pid, log

    def suspend(self, pid, **env):
        p = subprocess.run([self.tool, "--timeout-ms", "10000", "suspend", str(pid)], capture_output=True, text=True,
                           timeout=60, env=dict(os.environ, LD_LIBRARY_PATH=os.path.join(self.tmp, "tool"), **env))
        if "holder pid=" in p.stdout:
            holder = int(p.stdout.split("holder pid=")[1].split()[0])
            self.addCleanup(self.kill_holder, holder)
        return p

    def kill_holder(self, pid):
        try:
            with open("/proc/%d/cmdline" % pid, "rb") as f:
                if f.read().split(b"\0")[0] != self.tool.encode():
                    return
            os.kill(pid, 9)
        except OSError:
            pass

    def cmds(self, log):
        with open(log) as f:
            return [l.rstrip("\n") for l in f]

    def after_release(self, cmds):
        rel = [i for i, c in enumerate(cmds) if c.startswith("release")]
        self.assertTrue(rel, cmds)
        return [c for c in cmds[rel[0]:] if c.startswith("void")]

    def test_tool_refuses_to_freeze_with_an_incomplete_thread_list(self):
        # Pass 17: a "tids" reply that leaves the control thread out (as the
        # library's did with no free fd) or is cut short: the tool freezes
        # nothing (every later request answered), rather than freeze the
        # control thread and hang on its next request.
        for opt in ("tidsnoc", "tidsjunk"):
            with self.subTest(opt=opt):
                pid, log = self.rank(opt)
                p = self.suspend(pid)
                out = p.stdout + p.stderr
                self.assertNotEqual(p.returncode, 0, out)
                self.assertIn("named its own threads incompletely", out)
                self.assertNotRegex(out, r"froze [0-9]+ thread")
                # Released before the freeze: the rollback needs "void"
                # first (CodeRabbit #4189, T19), which cannot freeze either
                # and the shim refuses unfrozen after a release, so the
                # rollback is a failed one, never "resumed"; every request
                # is still answered.
                self.assertIn("suspend failed and so did the rollback", out)
                self.assertIn('"source":"unknown","class":"rollback"', out)
                # The refused rollback "void 0" came after the release, and
                # nothing was undone before it (CodeRabbit #4189, N13).
                cmds = self.cmds(log)
                after = cmds[[i for i, c in enumerate(cmds) if c.startswith("release")][0] + 1:]
                voids = [i for i, c in enumerate(after) if c.split(" ")[:2] == ["void", "0"]]
                self.assertTrue(voids, cmds)
                self.assertFalse([c for c in after[:voids[0]] if c.split(" ")[0] in ("load", "remap", "resume")], cmds)
                self.assertIn("void 0", cmds[-1])

    def test_t9_tool_refuses_to_checkpoint_a_process_with_a_keeper(self):
        pid, log = self.rank("keeper")
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("nvsnap-gs-keep", out)
        self.assertNotIn("suspended; holder pid=", out)

    def test_t9_tool_voids_frozen_after_release_and_checkpoints(self):
        pid, log = self.rank()
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 0, out)
        cmds = self.cmds(log)
        voids = self.after_release(cmds)
        self.assertEqual(voids, [voids[0]], cmds)
        self.assertTrue(voids[0].endswith("frozen=1"), cmds)
        # Before the release: the probe that the library knows "void", and
        # before the memory guard's "plan" (the probe comes first).
        self.assertIn("void 0 frozen=0", cmds[:cmds.index(voids[0])], cmds)
        self.assertIn("plan", cmds, cmds)
        self.assertLess(cmds.index("void 0 frozen=0"), cmds.index("plan"), cmds)

    def test_t10_rollback_void_tracks_actual_release_progress(self):
        for case, dropped, loaded in (("first", "00", 0), ("second", "10", 1), ("both", "11", 2)):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertTrue(out["quiesce"].startswith("ok"), out)
                self.assertTrue(out["release"].startswith("ok" if loaded == 2 else "err_release:_save_allocation"), out)
                self.assertEqual(out["dropped"], dropped, out)
                self.assertTrue(out["void"].startswith("ok_2_fd" if loaded else "ok_not_released"), out)
                self.assertEqual(out["voided"], "1" if loaded else "0", out)
                self.assertEqual(out["kept"], "0" if loaded else "1", out)
                self.assertEqual(out["keeper"], "0" if loaded else "1", out)
                self.assertEqual(out["other"], "1", out)
                self.assertEqual(out["exps"], "0" if loaded else "2", out)
                self.assertEqual(out["same_b"], "0" if loaded == 2 else "1", out)
                self.assertTrue(out["load"].startswith(f"ok_loaded_{loaded}_"), out)
                for key in ("remap", "resume", "whose", "again"):
                    self.assertTrue(out[key].startswith("ok"), out)

    def test_t10_lock_failure_after_release_voids_frozen_before_the_undo(self):
        pid, log = self.rank()
        p = self.suspend(pid, STUB_LOCK_FAIL="1")
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        cmds = self.cmds(log)
        rel = [i for i, c in enumerate(cmds) if c.startswith("release")]
        voids = [i for i, c in enumerate(cmds) if c.startswith("void") and rel and i > rel[0]]
        self.assertEqual(len(voids), 1, cmds)
        self.assertTrue(cmds[voids[0]].endswith("frozen=1"), cmds)
        undo = [i for i, c in enumerate(cmds) if c.split(" ")[0] in ("remap", "resume", "load")]
        self.assertTrue(undo and voids[0] < undo[0], cmds)
        self.assertIn("rolled back, the workload runs as before", out)

    def test_t10_unfrozen_void_of_an_unreleased_pid_rolls_back(self):
        pid, log = self.rank("noptrace", "notreleased")
        p = self.suspend(pid, STUB_LOCK_FAIL="1")
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("rolled back, the workload runs as before", out)
        self.assertNotIn("suspend failed and so did the rollback", out)

    def test_t10_library_without_void_is_refused_before_any_release(self):
        # A library that does not know "void" cannot make the app's copies
        # of its exported fds safe: refused while quiesced, so nothing is
        # released, and the workload resumes (the capture falls back).
        pid, log = self.rank("novoid")
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn('refused: pid=%d\'s libnvsnap_gpushare does not know "void"' % pid, out)
        cmds = self.cmds(log)
        self.assertFalse([c for c in cmds if c.startswith("release")], cmds)
        self.assertTrue([c for c in cmds if c.startswith("resume")], cmds)
        self.assertNotIn("suspended; holder pid=", out)
        self.assertNotIn("suspend failed and so did the rollback", out)

    def test_r2_tool_rolls_back_on_rdma_left_at_void(self):
        # R2: "void" voided the copies and let the keeper go, but RDMA the
        # dump cannot take is left ("err rdma-left: ..."): the tool does not
        # checkpoint, and rolls back (load, remap, resume) as after a failed
        # release: the workload runs on, never "suspended", never a failed
        # rollback.
        pid, log = self.rank("rdmaleft")
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn('pid=%d: RDMA left at "void" (above): not checkpointed, rolling back' % pid, out)
        self.assertNotIn("suspend failed and so did the rollback", out)
        self.assertNotIn("suspended; holder pid=", out)
        self.assertIn("suspend failed; rolled back, the workload runs as before", out)
        self.assertIn('"outcome":"failed","source":"resumed","class":"release"', out)
        cmds = self.cmds(log)
        after = cmds[[i for i, c in enumerate(cmds) if c.startswith("void") and "frozen=1" in c][-1]:]
        self.assertTrue([c for c in after if c.startswith("resume")], cmds)

    def test_t10_unfit_keeper_is_refused_before_the_guard_vote_and_release(self):
        # Review of #4181: "void 0" asks the shim whether its keeper is fit;
        # any answer but "ok not released" refuses while quiesced, before
        # the memory guard and the vote, and nothing is released.
        pid, log = self.rank("brokenkeeper")
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("refused: pid=%d's \"void\" probe: err keeper broken" % pid, out)
        cmds = self.cmds(log)
        # The guard asks each pid for its "plan": never, once refused.
        self.assertFalse([c for c in cmds if c.startswith("plan") or c.startswith("release")], cmds)
        self.assertTrue([c for c in cmds if c.startswith("resume")], cmds)
        self.assertNotIn("suspend failed and so did the rollback", out)

    def test_late_verbs_file_refused_at_release_rolls_back_and_the_next_capture_refuses(self):
        # External review 2026-12-14 (P1): with pidfd_getfd denied, NCCL's
        # first verbs device opened after the "void 0" probe is unkept, so
        # "release" refuses it, and the rollback's unarmed "void" refuses it
        # too ("err unkept ..."). Nothing was released: the rollback goes on
        # through resume ("resumed"), never "unknown". A second capture
        # then fails at "quiesce" (the file is still open) and resumes,
        # with no holder left.
        pid, log = self.rank("lateverbs")
        p = self.suspend(pid)
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertNotIn("suspend failed and so did the rollback", out)
        self.assertIn('"source":"resumed"', out)
        cmds = self.cmds(log)
        voids = self.after_release(cmds)
        self.assertTrue(voids, cmds)
        rel = [i for i, c in enumerate(cmds) if c.startswith("release")][0]
        undo = [c for c in cmds[rel:] if c.split(" ")[0] == "resume"]
        self.assertTrue(undo, cmds)
        p2 = self.suspend(pid)
        out2 = p2.stdout + p2.stderr
        self.assertNotEqual(p2.returncode, 0, out2)
        self.assertIn("err unkept verbs file", out2)
        self.assertIn('"source":"resumed","class":"quiesce"', out2)
        self.assertNotIn("suspended; holder pid=", out2)
        self.assertNotIn("suspend failed and so did the rollback", out2)

    def test_t10_freeze_failure_there_is_a_failed_rollback(self):
        pid, log = self.rank("noptrace")
        p = self.suspend(pid, STUB_LOCK_FAIL="1")
        out = p.stdout + p.stderr
        self.assertNotEqual(p.returncode, 0, out)
        self.assertIn("suspend failed and so did the rollback", out)
        # Asked unfrozen at most (the shim refuses that after a release).
        # A pid whose own release failed answers "ok not released" unfrozen:
        # that, and only that, lets the rollback run.
        self.assertFalse([c for c in self.cmds(log) if c.startswith("void") and not c.endswith("frozen=0")], out)

    def test_freeze_failure_after_release_and_lock_voids_before_the_undo(self):
        # CodeRabbit (#4189, T19): the freeze after a successful release and
        # lock failed, and the undo reloaded, remapped and resumed with the
        # app's copies of its exported fds never resolved. "void" runs
        # first, as after a failed release or lock: a pid that cannot be
        # frozen answers unfrozen only if its own release failed; any other
        # answer is a failed rollback, never "resumed". The freeze fails
        # by injection (STUB_FREEZE_FAIL), after the lock succeeded,
        # whatever the host's ptrace policy (CodeRabbit #4189, N14).
        pid, log = self.rank()
        p = self.suspend(pid, STUB_FREEZE_FAIL="1")
        out = p.stdout + p.stderr
        self.assertEqual(p.returncode, 30, out)
        self.assertIn("pid=%d lock=CUDA_SUCCESS" % pid, out)
        self.assertIn("pid=%d get restore thread failed" % pid, out)
        self.assertIn("suspend failed and so did the rollback", out)
        self.assertIn('"source":"unknown","class":"rollback"', out)
        cmds = self.cmds(log)
        after = cmds[[i for i, c in enumerate(cmds) if c.startswith("release")][0]:]
        self.assertIn("void 0 rollback frozen=0", after, cmds)
        self.assertFalse([c for c in after if c.split(" ")[0] in ("load", "remap", "resume")], cmds)
        # Released nothing (its release failed, as the shim says, and its
        # "release" answered an error: CodeRabbit #4189, N15): the void
        # before the undo cannot freeze it either, and "ok not released"
        # unfrozen lets the rollback run.
        pid, log = self.rank("notreleased")
        p = self.suspend(pid, STUB_FREEZE_FAIL="1")
        out = p.stdout + p.stderr
        self.assertIn("pid=%d release: err release failed (test: notreleased)" % pid, out)
        self.assertIn('"outcome":"failed","source":"resumed","class":"release"', out)
        self.assertIn("rolled back, the workload runs as before", out)
        self.assertNotIn("suspend failed and so did the rollback", out)
        cmds = self.cmds(log)
        self.assertIn("void 0 frozen=0", cmds[:cmds.index("release")], cmds)
        voids = [i for i, c in enumerate(cmds) if c == "void 0 rollback frozen=0"]
        undo = [i for i, c in enumerate(cmds) if c.split(" ")[0] in ("load", "remap", "resume")]
        self.assertTrue(voids and undo and cmds.index("release") < voids[-1] < undo[0], cmds)


if __name__ == "__main__":
    unittest.main(verbosity=2)
