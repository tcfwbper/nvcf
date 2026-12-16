#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""R1': the shim acts only on fd numbers it owns.

A number the app owns (it, or a library, created or received it) is never
closed, dup2'd over or written by the shim, and the shim keeps no copy of
one whose identity it must prove later: only "void", with the app's
threads frozen, acts on app numbers. An import's fd is therefore held by
the keeper in its own table, never as a dup in the app's.

No GPU: a probe includes gpushare.c against a stub driver (see
test_fd_identity.py). The test checks that:

  * an import whose exporter is not found keeps nothing in the app's
    table: 1000 import/release cycles under a 96-fd limit (kcmp working
    and denied) leave the app's next pipe2 its fds; the fd count is the
    same during an import as before it; an app thread that closes and
    reuses every number the shim added (before the release, and at the
    drop itself, through a test hook) never loses its file; an exporter
    that registers after the import is still found, through the
    keeper's copy; with no keeper, nothing is kept and "quiesce"
    refuses; the keeper's reference goes with the import;
  * 1000 import, export, lease, fork, fork+exec and quiesce cycles,
    under the same limit, unconfined, with kcmp denied, with pidfd_getfd
    denied and with both denied (RuntimeDefault), leave the app's fd count
    as it was; a fork child keeps every number it inherited, and an
    exec'd child inherits no fd of the shim's;
  * a fork at the instant the shim closes a global fd (a lease ending, a
    failed control socket) leaves the child's app file at that number;
    no close() of such a variable exists outside shim_fd_close; a child
    made without atfork handlers forgets the inherited lease;
  * a handoff that fails (a full fd table, busy senders) leaves only its
    import or export unkept: "void 0" and "quiesce" refuse, naming it,
    while it lives, and pass once it is released; the keeper stays up;
  * the shim never closes, dup2s over or writes to a number the app owns
    (a test hook over every close, dup2, dup3, write, writev and sendmsg
    the shim makes in the app's table), through an import, quiesce,
    release, resume, open, hold, lease and a fork, and every app fd is
    the same file at the end;
  * a fork child forgets the control socket, lease pidfd and IMEX event
    fds without closing them. The child's own file at a reused number
    survives its first use of the shim, and its control socket answers.

The lease, listener and peer socket cases are a documented limit (R1' in
docs/design/GPUSHARE.md): an app that closes a number the shim owns. They
record what happens and assert nothing.

The import cases fail on 599db5d0d, which kept a dup in the app's table;
the fork child case fails on 36f2a6b6f.

Run: python3 -I tests/gpushare/host/test_import_keeper.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_fd_identity as F  # noqa: E402

PROBE = r'''
#define _GNU_SOURCE
#include <dirent.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>
static void drop_hook(void);
#define GPUSHARE_IMPORT_DROP_HOOK() drop_hook()
/* "burst": a handoff's sender waits here, before it closes its copy of
 * the app's table, while ksend_hold is set (a slow close: many app fds). */
static volatile int ksend_hold;
/* "evreuse", "evheld", "evfreeze": the GPU device files import events are made from
 * (a file of the test's), and a use of one held in ev_use while ev_hold. */
static char ev_dev[64];
#define GPUSHARE_NVIDIA_DEV ev_dev
static volatile int ev_hold, ev_in;
static __thread int ev_nohold;  /* this thread's uses are never held */
#define GPUSHARE_EV_USE_HOOK(fd) do { if (ev_hold && !ev_nohold) { ev_in = 1; for (int i_ = 0; ev_hold && i_ < 5000; i_++) usleep(1000); } } while (0)
/* "evwindow": "release" pauses in ev_retire, after the wake is in place
 * and before its use ends, while win_armed. */
static volatile int win_armed, win_go, win_done;
#define GPUSHARE_EV_RETIRE_HOOK() do { if (win_armed) { win_armed = 0; win_go = 1; \
    for (int i_ = 0; !win_done && i_ < 3000; i_++) usleep(1000); } } while (0)
#define GPUSHARE_KSEND_CLOSE_HOOK() do { while (__atomic_load_n(&ksend_hold, __ATOMIC_SEQ_CST)) usleep(1000); } while (0)
/* R1': every close, dup2/dup3 target and write the shim makes is checked
 * against the numbers the app owns (app_owned, set by the "appowned"
 * case). The shim is compiled with these in place of the libc calls. */
static char app_owned[4096];
static int touched, touched_fd = -1;
static char touched_how[16];
static void touch(int fd, const char *how)
{
    /* Only in the app's table: the keeper and its threads have their own
     * (KCMP_FILES: does this thread share the main thread's table?). */
    if (syscall(SYS_kcmp, getpid(), syscall(SYS_gettid), 2 /* KCMP_FILES */, 0, 0) != 0) return;
    if (fd >= 0 && fd < 4096 && app_owned[fd] && !touched++) {
        touched_fd = fd;
        snprintf(touched_how, sizeof(touched_how), "%s", how);
    }
}
/* Race hooks: before and after each close of the shim's (see
 * "leasefork", "closerace"). */
static void (*before_close)(int fd);
static void (*after_close)(int fd);
static int hk_close(int fd)
{
    touch(fd, "close");
    if (before_close) before_close(fd);
    int r = close(fd);
    if (after_close) after_close(fd);
    return r;
}
static int hk_dup2(int a, int b) { touch(b, "dup2"); return dup2(a, b); }
static int hk_dup3(int a, int b, int f) { touch(b, "dup3"); return dup3(a, b, f); }
static ssize_t hk_write(int fd, const void *b, size_t n) { touch(fd, "write"); return write(fd, b, n); }
static ssize_t hk_writev(int fd, const struct iovec *v, int n) { touch(fd, "writev"); return writev(fd, v, n); }
static ssize_t hk_sendmsg(int fd, const struct msghdr *m, int f) { touch(fd, "sendmsg"); return sendmsg(fd, m, f); }
#define close(fd) hk_close(fd)
#define dup2(a, b) hk_dup2(a, b)
#define dup3(a, b, f) hk_dup3(a, b, f)
#define write(fd, b, n) hk_write(fd, b, n)
#define writev(fd, v, n) hk_writev(fd, v, n)
#define sendmsg(fd, m, f) hk_sendmsg(fd, m, f)
#include "gpushare.c"
#undef close
#undef dup2
#undef dup3
#undef write
#undef writev
#undef sendmsg
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <sys/ptrace.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
static void sp(char *s) { for (; *s; s++) if (*s == ' ') *s = '_'; }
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
/* Deny syscalls nrs (EPERM) for every thread: "nogetfd" denies
 * pidfd_getfd (the socket handoff), "rtd" also kcmp (containerd's and
 * Docker's RuntimeDefault without CAP_SYS_PTRACE). */
static int deny_nrs(int n, const int *nrs)
{
    struct sock_filter f[16];
    int k = 0;
    f[k++] = (struct sock_filter)BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr));
    for (int i = 0; i < n; i++) {
        f[k++] = (struct sock_filter)BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, nrs[i], 0, 1);
        f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | EPERM);
    }
    f[k++] = (struct sock_filter)BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW);
    struct sock_fprog p = { (unsigned short)k, f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0)) return -1;
    return (int)syscall(SYS_seccomp, SECCOMP_SET_MODE_FILTER, SECCOMP_FILTER_FLAG_TSYNC, &p);
}
static int deny_env(const char *env)
{
    static const int getfd[] = { SYS_pidfd_getfd }, both[] = { SYS_kcmp, SYS_pidfd_getfd };
    if (!strcmp(env, "nogetfd")) return deny_nrs(1, getfd);
    if (!strcmp(env, "rtd")) return deny_nrs(2, both);
    return 0;
}
/* The numbers open in this process's (the app's) table, but the
 * directory's own: in fds[] (1 each), and how many. */
#define NFD 4096
static int fdlist(char *fds)
{
    if (fds) memset(fds, 0, NFD);
    DIR *d = opendir("/proc/self/fd");
    if (!d) return -1;
    int n = 0, me = dirfd(d);
    struct dirent *e;
    while ((e = readdir(d)))
        if (e->d_name[0] != '.' && atoi(e->d_name) != me) {
            n++;
            if (fds && atoi(e->d_name) < NFD) fds[atoi(e->d_name)] = 1;
        }
    closedir(d);
    return n;
}
static int link_is(int fd, const char *prefix)
{
    char p[64], r[128];
    snprintf(p, sizeof(p), "/proc/self/fd/%d", fd);
    ssize_t n = readlink(p, r, sizeof(r) - 1);
    r[n < 0 ? 0 : n] = 0;
    return n > 0 && !strncmp(r, prefix, strlen(prefix));
}
static int is_pipe(int fd) { return link_is(fd, "pipe:"); }
/* The keeper's references to imports' fds. */
static int urefs(void)
{
    int k = 0;
    pthread_mutex_lock(&klmu);
    for (int i = 0; i < n_krefs; i++) k += krefs[i].kind == 'u';
    pthread_mutex_unlock(&klmu);
    return k;
}
static int urefs_settle(int want)  /* 1 s at most */
{
    int k = -1;
    for (int i = 0; i < 100 && (k = urefs()) != want; i++) usleep(10000);
    return k;
}
/* What "quiesce" and "release" would refuse on (see shared_refusal). */
static void refusal(char *rep, size_t n)
{
    rep[0] = 0;
    pthread_mutex_lock(&mu);
    shared_refusal(rep, n);
    pthread_mutex_unlock(&mu);
    if (!rep[0]) snprintf(rep, n, "none");
    sp(rep);
}
/* An fd from an exporter no shim on this node knows (another pod, or a
 * peer that answered busy), imported then closed, as NCCL does. */
static int imp_one(CUmemGenericAllocationHandle *h)
{
    int x = memfd_create("peer-export", MFD_CLOEXEC);
    if (x < 0 || w_import(h, (void *)(uintptr_t)x, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) return -1;
    close(x);
    return 0;
}
/* One request to this process's own control thread, as the tool sends it. */
static int ctl(const char *cmd, char *rep, size_t n)
{
    return request(getpid(), cmd, -1, rep, n, NULL);
}

/* The hostile app thread: it closes every number added to the app's table
 * since base and reuses it for a pipe (read end; the write end is closed,
 * so a read there ends at once), as a double close then a pipe2 would.
 * Each number reused is recorded, and later checked to be a pipe still. */
static char base[NFD];
static int reuse_armed, hook_ran, reused[64], n_reused;
static pthread_mutex_t reuse_mu = PTHREAD_MUTEX_INITIALIZER;
static void reuse_now(void)
{
    char now[NFD];
    if (fdlist(now) < 0) return;
    pthread_mutex_lock(&reuse_mu);
    for (int f = 3; f < NFD && n_reused < 64; f++) {
        if (!now[f] || base[f]) continue;
        int p[2];
        close(f);
        if (pipe2(p, O_CLOEXEC)) continue;
        close(p[1]);
        if (p[0] != f) { dup2(p[0], f); close(p[0]); }
        base[f] = 1;
        reused[n_reused++] = f;
    }
    pthread_mutex_unlock(&reuse_mu);
}
static int reused_lost(void)
{
    int lost = 0;
    for (int i = 0; i < n_reused; i++) lost += !is_pipe(reused[i]);
    return lost;
}
/* At the shim's drop of an import's fd (reuse armed). */
static void drop_hook(void)
{
    hook_ran++;
    if (reuse_armed) reuse_now();
}

/* N cycles of one kind under a 96-fd limit: the app's fd count after
 * them, and whether its pipe2 then works. */
static void limit96(void)
{
    struct rlimit rl = { 96, 96 };
    if (setrlimit(RLIMIT_NOFILE, &rl)) exit(3);
}
/* The app's fd count once no thread of the shim's is starting up (the
 * control thread's first backtrace loads the unwinder: a short-lived fd). */
static int settled_count(void)
{
    int a = fdlist(NULL), b;
    for (int i = 0; i < 100; i++, a = b) {
        usleep(20000);
        if ((b = fdlist(NULL)) == a) return a;
    }
    return a;
}
static void cycles_result(int n0, int bad)
{
    int p[2], ok = pipe2(p, O_CLOEXEC) == 0, e = ok ? 0 : errno;
    int after = settled_count() - 2 * ok;
    printf("failed_at=%d pipe2=%d errno=%d before=%d after=%d\n", bad, ok, e, n0, after);
}

/* A fake peer: a process listening on a control socket name of its own,
 * which answers its first request only once told to (go), as a peer
 * whose control thread is busy would. */
static pid_t fake_peer(int *accepted_r, int *go_w)
{
    int acc[2], go[2], up[2];
    if (pipe(acc) || pipe(go) || pipe(up)) return -1;
    pid_t k = fork();
    if (k < 0) return -1;
    if (!k) {
        struct sockaddr_un a;
        socklen_t len = sock_addr(getpid(), &a);
        int ls = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (ls < 0 || bind(ls, (struct sockaddr *)&a, len) || listen(ls, 4)) _exit(3);
        char b = 'u';
        if (write(up[1], &b, 1) != 1) _exit(3);
        int s = accept4(ls, NULL, NULL, SOCK_CLOEXEC);
        char m[256];
        if (s < 0 || recv(s, m, sizeof(m), 0) < 0) _exit(3);
        if (write(acc[1], "a", 1) != 1 || read(go[0], &b, 1) != 1) _exit(3);
        msg_send(s, "err not ours", -1);
        usleep(100000);
        _exit(0);
    }
    char b;
    close(acc[1]), close(go[0]), close(up[1]);
    if (read(up[0], &b, 1) != 1) return -1;
    close(up[0]);
    *accepted_r = acc[0], *go_w = go[1];
    return k;
}
/* A fork race at a shim close (after_close): the closing thread pauses
 * right after it closes number fd (gate 1) until the app has opened a file
 * there and forked (gate 2). Only on the thread named by fr_on. */
static volatile int fr_armed, fr_state, fr_num = -1;
static __thread int fr_me;
static double now_s(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec / 1e9; }
static void fr_after_close(int fd)
{
    if (!fr_armed || !(fr_me || ctl_thread) || (fr_num >= 0 && fd != fr_num)) return;
    fr_armed = 0;
    __atomic_store_n(&fr_num, fd, __ATOMIC_SEQ_CST);
    __atomic_store_n(&fr_state, 1, __ATOMIC_SEQ_CST);
    double t0 = now_s();
    while (__atomic_load_n(&fr_state, __ATOMIC_SEQ_CST) != 2 && now_s() - t0 < 5) usleep(1000);
}
/* The app, while the shim's thread waits at gate 1: opens pipes until one
 * lands at the freed number (ordinary opens: the lowest free number),
 * forks, and the child says whether that pipe is still its file. Prints
 * "<what>_num=N app_pipe_num=M child_app_pipe_kept=K parent_pipe_ok=P". */
static int fr_fork_check(const char *what)
{
    double t0 = now_s();
    while (__atomic_load_n(&fr_state, __ATOMIC_SEQ_CST) != 1 && now_s() - t0 < 5) usleep(1000);
    if (fr_state != 1) { printf("hook_ran=0\n"); return 3; }
    int n = fr_num, p[2] = { -1, -1 };
    for (int tries = 0; tries < 64; tries++) {
        if (pipe2(p, O_CLOEXEC)) return 3;
        if (p[0] == n || p[1] == n) break;
    }
    int mine = p[0] == n ? p[0] : p[1];
    struct stat s0;
    if (mine != n || fstat(mine, &s0)) { printf("app_pipe_at_num=0\n"); return 3; }
    int res[2];
    if (pipe(res)) return 3;
    pid_t k = fork();
    if (!k) {
        struct stat s1;
        char o[8];
        snprintf(o, sizeof(o), "%d", fstat(mine, &s1) == 0 && s1.st_ino == s0.st_ino && s1.st_dev == s0.st_dev);
        if (write(res[1], o, strlen(o) + 1) < 0) _exit(4);
        _exit(0);
    }
    __atomic_store_n(&fr_state, 2, __ATOMIC_SEQ_CST);
    close(res[1]);
    char o[8] = "";
    if (read(res[0], o, sizeof(o) - 1) < 0) return 4;
    int st = 0;
    waitpid(k, &st, 0);
    printf("%s_num=%d app_pipe_num=%d child_app_pipe_kept=%s parent_pipe_ok=%d child_status=%d\n", what, n, mine, o,
           is_pipe(mine), st);
    return 0;
}
static void *send_cmd(void *a)
{
    char r[256];
    fr_me = 1;
    ctl((const char *)a, r, sizeof(r));
    return NULL;
}
static void *start_ctl_thread(void *a)
{
    fr_me = 1;
    start_ctl();
    return a;
}
/* The driver for the "ev" cases (in place of the real ioctl):
 * an OS event is registered on any file; a fabric import finds its event
 * only when given an open fd; any other 'F' request on a number other
 * than libcuda's device file is recorded (ev_seen_fd), as a stand-in's. */
static int ev_libcuda_fd = -1, ev_seen_fd = -2, sub_fds[16], n_sub;
static int fake_ioctl(int fd, unsigned long req, ...)
{
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (req == NV_IOC(NV_ESC_RM_CONTROL, struct rm_control) && ((struct rm_control *)arg)->cmd == CMD_SUBSCRIBE_IMEX) {
        if (n_sub < 16) sub_fds[n_sub++] = fd;  /* a subscription, on fd */
        ((struct rm_control *)arg)->status = 0;
        return 0;
    }
    if (req == NV_IOC(NV_ESC_ALLOC_OS_EVENT, struct rm_os_event)) { ((struct rm_os_event *)arg)->status = 0; return 0; }
    if (req == NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc)) {
        struct rm_alloc *a = arg;
        if (a->hClass == NV00F9_MEMORY_FABRIC_IMPORT_V2) {
            struct rm_fabric_import *p = (void *)(uintptr_t)a->pAllocParms;
            int e = (int)(long long)p->pOsEvent;
            a->status = e >= 0 && fcntl(e, F_GETFD) >= 0 ? 0 : NV_ERR_OBJECT_NOT_FOUND;
        }
        return 0;
    }
    if (((req >> 8) & 0xff) == 'F' && fd != ev_libcuda_fd) {
        __atomic_store_n(&ev_seen_fd, fd, __ATOMIC_SEQ_CST);
        if (fd < 0) { errno = EBADF; return -1; }
        return 0;
    }
    return (int)syscall(SYS_ioctl, fd, req, arg);
}
/* libcuda's thread: a fabric import (the shim gives it an import event),
 * then, told to (ev_stage 2), a wait on its OS event as libcuda makes it
 * after a restore: poll and an 'F' ioctl on fd -1. */
static volatile int ev_stage, ev_num = -1, ev_import_status = -1, ev_poll = -9, ev_ioctl = -9;
static void *ev_thread(void *arg)
{
    (void)arg;
    struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
    struct rm_alloc a = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
    ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
    ev_import_status = (int)a.status;
    ev_num = (int)(long long)fp.pOsEvent;
    __atomic_store_n(&ev_stage, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; __atomic_load_n(&ev_stage, __ATOMIC_SEQ_CST) < 2 && i < 10000; i++) usleep(1000);
    struct pollfd q = { -1, POLLIN, 0 };
    ev_poll = poll(&q, 1, 0);
    int x = 0;
    ev_ioctl = ioctl(-1, NV_IOC(1, int), &x);
    __atomic_store_n(&ev_stage, 3, __ATOMIC_SEQ_CST);
    return NULL;
}
static int ev_setup_as(char *dir, int fifo)
{
    if (!mkdtemp(dir)) return -1;
    char f[96];
    snprintf(ev_dev, sizeof(ev_dev), "%s/nvidia", dir);
    snprintf(f, sizeof(f), "%s/nvidia0", dir);
    if (fifo && mkfifo(f, 0600)) return -1;
    int d = open(f, O_RDWR | O_CREAT | O_CLOEXEC, 0600);
    if (d < 0) return -1;
    ev_libcuda_fd = d;
    real_ioctl = fake_ioctl;
    return 0;
}
/* The device file a regular file (always readable), or a FIFO nobody
 * writes (a poll on an event made from it waits, as on a real one). */
static int ev_setup(char *dir) { return ev_setup_as(dir, 0); }
/* libcuda's thread waiting on its event in ppoll (timeout 4 s), as after
 * a restore: ppoll on fd -1. */
static volatile int evp_tid, evp_r = -9, evp_revents = -9, evp_fd = -9;
static volatile double evp_secs;
static void *evp_thread(void *arg)
{
    (void)arg;
    evp_tid = (int)syscall(SYS_gettid);
    struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
    struct rm_alloc a = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
    ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
    ev_import_status = (int)a.status;
    ev_num = (int)(long long)fp.pOsEvent;
    __atomic_store_n(&ev_stage, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; __atomic_load_n(&ev_stage, __ATOMIC_SEQ_CST) < 2 && i < 10000; i++) usleep(1000);
    struct pollfd q = { -1, POLLIN, 0 };
    struct timespec ts = { 4, 0 };
    double t0 = now_s();
    evp_r = ppoll(&q, 1, &ts, NULL);
    evp_secs = now_s() - t0;
    evp_revents = q.revents, evp_fd = q.fd;
    __atomic_store_n(&ev_stage, 3, __ATOMIC_SEQ_CST);
    return NULL;
}
/* "closerace": the shim's variable, its number and file, the app's
 * file and where the app put it; the hooks count the closes of each. */
static int cr_v = -1, cr_s = -1, cr_app = -1;
static volatile int cr_got = -1, cr_go, cr_entered, cr_shim_closes, cr_app_closes;
static ino_t cr_shim_ino, cr_app_ino;
static void cr_wait_app(void) { for (int i = 0; __atomic_load_n(&cr_got, __ATOMIC_SEQ_CST) < 0 && i < 200; i++) usleep(1000); }
static void cr_before(int fd)
{
    if (fd != cr_s) return;
    if (__atomic_add_fetch(&cr_entered, 1, __ATOMIC_SEQ_CST) > 1) cr_wait_app();  /* a second close of the number */
    struct stat st;
    if (fstat(fd, &st) == 0) {
        if (st.st_ino == cr_shim_ino) __atomic_add_fetch(&cr_shim_closes, 1, __ATOMIC_SEQ_CST);
        else if (st.st_ino == cr_app_ino) __atomic_add_fetch(&cr_app_closes, 1, __ATOMIC_SEQ_CST);
    }
}
static void cr_after(int fd) { if (fd == cr_s) cr_wait_app(); }
static void *cr_closer(void *arg)
{
    (void)arg;
    while (!__atomic_load_n(&cr_go, __ATOMIC_SEQ_CST)) ;
    shim_fd_close(&cr_v);
    return NULL;
}
static void *cr_app_thread(void *arg)
{
    (void)arg;
    while (!__atomic_load_n(&cr_go, __ATOMIC_SEQ_CST)) ;
    for (double t0 = now_s(); now_s() - t0 < 1.0;) {
        if (fcntl(cr_s, F_GETFD) >= 0) continue;
        int x = fcntl(cr_app, F_DUPFD_CLOEXEC, cr_s);
        if (x == cr_s) { __atomic_store_n(&cr_got, x, __ATOMIC_SEQ_CST); return NULL; }
        if (x >= 0) close(x);
    }
    return NULL;
}
/* "armvoid": cmd to this process's control thread with every thread
 * but the shim's own ("tids") frozen, as the tool sends the armed "void"
 * (the review of 3acc0e46e, H1). */
static int frozen_request(const char *cmd, char *rep, size_t n)
{
    int p[2];
    if (pipe(p)) return -1;
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
    pid_t parent = getpid(), k = fork();
    if (k < 0) return -1;
    if (!k) {
        int tids[64], nt = 0, own[8], no = 0;
        char path[64], r[512] = "";
        if (request(parent, "tids", -1, r, sizeof(r), NULL) == 0 && !strncmp(r, "ok tids", 7)) {
            char *t = r + 7;
            int w;
            for (int x; no < 8 && sscanf(t, " %*c:%d:%*u%n", &x, &w) == 1; t += w) own[no++] = x;
        }
        r[0] = 0;
        snprintf(path, sizeof(path), "/proc/%d/task", parent);
        DIR *d = opendir(path);
        for (struct dirent *e; d && (e = readdir(d));) {
            int tid = atoi(e->d_name), mine = 0;
            for (int i = 0; i < no; i++) mine |= own[i] == tid;
            if (tid <= 0 || nt == 64 || mine) continue;
            if (ptrace(PTRACE_SEIZE, tid, 0, 0) || ptrace(PTRACE_INTERRUPT, tid, 0, 0)) _exit(3);
            int st;
            waitpid(tid, &st, __WALL);
            tids[nt++] = tid;
        }
        if (d) closedir(d);
        request(parent, cmd, -1, r, sizeof(r), NULL);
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
static volatile int av_done, av_r = -9, av_rdma_fd = -1;
static void *av_import(void *a)
{
    (void)a;
    CUmemGenericAllocationHandle h = 0;
    av_r = imp_one(&h);
    av_done = 1;
    return NULL;
}
/* NCCL's verbs library opening its first device: the shim is told of
 * the device's file (as ibv_open_device does with no fence held). */
static void *av_rdma(void *a)
{
    (void)a;
    av_rdma_fd = memfd_create("verbs", MFD_CLOEXEC);
    nvsnap_gpushare_rdma_fd(av_rdma_fd, 1);
    av_r = av_rdma_fd < 0;
    av_done = 1;
    return NULL;
}
/* "postqimp": libcuda's own import calls, counted. */
static __typeof__(r_import) pq_orig;
static volatile int pq_calls;
static CUresult pq_count(CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType t)
{
    __atomic_add_fetch(&pq_calls, 1, __ATOMIC_SEQ_CST);
    return pq_orig(h, os, t);
}
/* "ctlemfile": a request sent from another thread, its reply and time. */
static volatile int ce_rc = -9;
static volatile double ce_secs;
static char ce_rep[GPUSHARE_REPLY_MAX];
static void *ce_req(void *a)
{
    double t0 = now_s();
    ce_rc = ctl((const char *)a, ce_rep, sizeof(ce_rep));
    ce_secs = now_s() - t0;
    return NULL;
}
static void ev_wait_stage(int st) { for (int i = 0; __atomic_load_n(&ev_stage, __ATOMIC_SEQ_CST) < st && i < 10000; i++) usleep(1000); }

/* "atforkorder": an app's atfork child handler, registered before the
 * shim's (a constructor that runs first: afo_arm 1) or after it (main:
 * afo_arm 2). It closes every inherited fd but its result pipe (at 900)
 * and puts a pipe of its own at each of the shim's numbers (afo_num),
 * keeping each read end (at 800 + i) so a write to it works. */
static volatile int afo_arm, afo_num[4], afo_n;
static ino_t afo_ino[4];
static void afo_handler(int which)
{
    if (afo_arm != which) return;
    syscall(SYS_close_range, 3U, 799U, 0U);
    for (int i = 0; i < afo_n; i++) {
        int p[2];
        if (pipe(p)) continue;
        dup2(p[0], 800 + i);
        dup2(p[1], afo_num[i]);
        struct stat st;
        afo_ino[i] = fstat(afo_num[i], &st) == 0 ? st.st_ino : 0;
        if (p[0] != 800 + i && p[0] != afo_num[i]) close(p[0]);
        if (p[1] != afo_num[i]) close(p[1]);
    }
}
/* "afoopen" (afo_arm 3): the app's handler, run before the shim's,
 * opens files of its own at the shim's numbers that are the same files
 * as the shim's: a pidfd of the lease holder at the lease's number, the
 * GPU device file at an import event's, and an eventfd with the wake's
 * count at the wake's. Each is dup'd at 800 + i so
 * the child can tell (kcmp) that its number still holds the app's open. */
static volatile pid_t afo_lpid;
static void afo_reopen(void)
{
    for (int i = 0; i < afo_n; i++) {
        char f[96];
        snprintf(f, sizeof(f), "%s0", ev_dev);
        int d = -1;
        if (i == 0) d = (int)syscall(SYS_pidfd_open, afo_lpid, 0);
        else if (i == 1) d = open(f, O_RDWR | O_CLOEXEC);
        else {  /* an eventfd with the wake's count */
            char p[48], b[512];
            snprintf(p, sizeof(p), "/proc/self/fdinfo/%d", afo_num[i]);
            int q = open(p, O_RDONLY | O_CLOEXEC);
            ssize_t n = q < 0 ? -1 : read(q, b, sizeof(b) - 1);
            if (q >= 0) close(q);
            char *c = n > 0 ? (b[n] = 0, strstr(b, "eventfd-count:")) : NULL;
            if (c) d = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
            unsigned long long v = c ? strtoull(c + 14, NULL, 16) : 0;
            if (d >= 0 && write(d, &v, sizeof(v)) != sizeof(v)) close(d), d = -1;
        }
        if (d < 0) continue;
        if (d != afo_num[i]) dup2(d, afo_num[i]), close(d);
        dup2(afo_num[i], 800 + i);
    }
}
/* Both processes reuse the event number for the same application open.
 * Wait here until the parent has retired its event and installed the alias. */
static int afo_ready[2];
static volatile int afo_match;
static void fork_ctx(void);
static void afo_before(void)
{
    if (afo_arm == 5) {
        if (nvsnap_ucx_in_use()) _exit(4);
        fork_ctx();  /* new in the child, before the shim's own handler */
    } else if (afo_arm == 4) {
        char b;
        int e = afo_num[0];
        close(afo_ready[1]);
        if (read(afo_ready[0], &b, 1) != 1 || dup2(ev_libcuda_fd, e) != e) _exit(4);
        afo_match = syscall(SYS_kcmp, getpid(), getppid(), KCMP_FILE, e, e) == 0;
    } else if (afo_arm == 3) afo_reopen();
    else afo_handler(1);
}
static void afo_after(void) { afo_handler(2); }
__attribute__((constructor(101))) static void afo_register_first(void) { pthread_atfork(NULL, NULL, afo_before); }

/* "forklock": a thread that holds one of the shim's locks across a fork. */
static volatile int fl_held, fl_done;
static void *fl_holder(void *a)
{
    pthread_mutex_lock(a);
    __atomic_store_n(&fl_held, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&fl_done, __ATOMIC_ACQUIRE)) usleep(1000);
    pthread_mutex_unlock(a);
    return NULL;
}
static pthread_mutex_t *lock_named(const char *n)
{
    struct { const char *n; pthread_mutex_t *m; } t[] = {
        { "ux_mu", &ux_mu }, { "ux_gate_mu", &ux_gate_mu }, { "ux_lib_mu", &ux_lib_mu },
        { "ux_holder_mu", &ux_holder_mu },
        { "mu", &mu }, { "imex_mu", &imex_mu }, { "untracked_mu", &untracked_mu }, { "sync_mu", &sync_mu },
        { "gate_mu", &gate_mu }, { "kmu", &kmu }, { "klmu", &klmu }, { "ksmu", &ksmu }, { "kqmu", &kqmu },
        { "kdmu", &kdmu }, { "khand_mu", &khand_mu }, { "rmu", &rmu }, { "smu", &smu }, { "nccl_mu", &nccl_mu },
    };
    for (size_t i = 0; i < sizeof(t) / sizeof(t[0]); i++) if (!strcmp(t[i].n, n)) return t[i].m;
    return NULL;
}
/* Like a UCX plugin's CUDA calls inside release and load, take mu again
 * on the control thread. A normal mutex in the child deadlocks here. */
static int ux_destroyed, ux_rebuilt, app_fd;
static void fork_cleanup(ucp_context_h ctx)
{
    slock(&mu);
    ux_destroyed++;
    pthread_mutex_unlock(&mu);
}
static ucs_status_t fork_init(unsigned a, unsigned b, const ucp_params_t *p, const ucp_config_t *c, ucp_context_h *ctx)
{
    slock(&mu);
    *ctx = (ucp_context_h)&ux_rebuilt;
    ux_rebuilt++;
    pthread_mutex_unlock(&mu);
    return UCS_OK;
}
static void fork_ctx(void)
{
    static struct ux_ucpl lib = { .init_version = fork_init, .cleanup = fork_cleanup };
    struct ux_obj *o = ux_new_obj(K_CTX, &ux_destroyed, &lib, NULL);
    o->app = &ux_destroyed;
    ux_add(o);
}

static pthread_barrier_t fork_start;
static void *fork_first(void *arg)
{
    pthread_barrier_wait(&fork_start);
    return (void *)(long)nvsnap_ucx_in_use();
}
static void fork_dev_release(void *arg) { ux_destroyed++; }

/* The last config has left the registry, but the call is still inside UCX. */
static void fork_config_release(ucp_config_t *c)
{
    __atomic_store_n(&fl_held, 1, __ATOMIC_RELEASE);
    while (!__atomic_load_n(&fl_done, __ATOMIC_ACQUIRE)) usleep(1000);
}
static void *fork_config(void *arg)
{
    static struct ux_ucpl lib = { .config_release = fork_config_release };
    struct ux_obj *o = ux_new_obj(K_CONFIG, arg, &lib, NULL);
    o->app = arg;
    ux_add(o);
    ucp_config_release(arg);
    return NULL;
}

static void fork_ucx(char *o, size_t n, pthread_mutex_t *m, const char *mode)
{
    if (!strcmp(mode, "live") || !strcmp(mode, "device") || !strcmp(mode, "active") || !strcmp(mode, "config")) {
        if (!strcmp(mode, "active")) ux_leave();  /* return through a parent frame */
        /* The intercepted call must make the refusal reachable on the
         * control socket even if the child never calls CUDA. */
        ucs_status_t s = ucp_request_check_status(&ux_destroyed);
        char check[160] = "";
        ctl("ucx", check, sizeof(check));
        ucx_dev_release(fork_dev_release, &ux_destroyed);
        ucp_request_free(&ux_destroyed);
        ucp_cleanup((ucp_context_h)&ux_destroyed);
        char a[160] = "", b[160] = "", c[160] = "";
        ctl("hold", a, sizeof(a));
        ctl("quiesce", b, sizeof(b));
        ctl("resume", c, sizeof(c));
        sp(a), sp(b), sp(c);
        snprintf(o, n, "hold=%s quiesce=%.40s resume=%s stale=%d", a, b, c,
                 ux_destroyed || ux_n_objs || ux_outstanding || ux_inflight || s != UCS_ERR_CANCELED ||
                 strncmp(check, "ok ucx", 6));
        return;
    }
    if (!strcmp(mode, "threads")) {
        /* The thread that wins the reset cannot clear the forking
         * thread's TLS. Its close must still reach the app's file. */
        pthread_t t[4];
        if (pthread_barrier_init(&fork_start, NULL, 4)) _exit(3);
        for (int i = 0; i < 4; i++)
            if (pthread_create(&t[i], NULL, fork_first, NULL)) _exit(3);
        for (int i = 0; i < 4; i++) {
            void *ret;
            if (pthread_join(t[i], &ret) || ret) _exit(3);
        }
    }
    if (app_fd) {
        int fd = app_fd;
        int rc = close(fd);
        snprintf(o, n, "closed=%d", !rc && fcntl(fd, F_GETFD) < 0 && errno == EBADF);
        return;
    }
    /* First entry in a raw child, before CUDA or the control thread. */
    if (nvsnap_ucx_in_use() != (afo_arm == 5) || pthread_mutex_trylock(m)) {
        snprintf(o, n, "inherited=1");
        return;
    }
    pthread_mutex_unlock(m);
    if (afo_arm != 5) fork_ctx();
    start_ctl();
    const char *cmd[] = { "hold", "quiesce", "release", "load", "remap", "resume" };
    for (unsigned i = 0; i < sizeof(cmd) / sizeof(cmd[0]); i++) {
        char r[160] = "";
        ctl(cmd[i], r, sizeof(r));
        if (strncmp(r, "ok", 2)) {
            sp(r);
            snprintf(o, n, "failed=%s reply=%s", cmd[i], r);
            return;
        }
    }
    snprintf(o, n, "destroyed=%d rebuilt=%d", ux_destroyed, ux_rebuilt);
}

/* What a fork-started worker does first: an import, an export, and its
 * control plane (hold, quiesce, resume); "ok" or what failed, in o. */
static void child_work(char *o, size_t n)
{
    CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                               .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } };
    CUmemGenericAllocationHandle h = 0, hi = 0;
    int fd = -1;
    int ir = imp_one(&hi);
    int er = w_mem_create(&h, 2 << 20, &pr, 0) || w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
    imex_resubscribe();
    start_ctl();
    char a[160] = "", b[160] = "", c[160] = "";
    ctl("hold", a, sizeof(a));
    ctl("quiesce", b, sizeof(b));
    ctl("resume", c, sizeof(c));
    sp(a), sp(b), sp(c);
    snprintf(o, n, "import=%d export=%d hold=%.30s quiesce=%.30s resume=%.30s", ir, er, a[0] ? a : "none",
             b[0] ? b : "none", c[0] ? c : "none");
}
/* Wait for a child's line on fd r (killed and reported if it takes more
 * than secs): its exit status in *st, or -1 when it hung. */
static int child_line(pid_t k, int r, char *o, size_t n, int secs, int *st)
{
    struct pollfd pw = { r, POLLIN, 0 };
    if (poll(&pw, 1, secs * 1000) != 1) {
        kill(k, SIGKILL);
        waitpid(k, st, 0);
        return -1;
    }
    ssize_t g = read(r, o, n - 1);
    o[g < 0 ? 0 : g] = 0;
    waitpid(k, st, 0);
    return 0;
}

/* Retire every import event, as "release" does. */
static void retire_all(void)
{
    pthread_mutex_lock(&imex_mu);
    for (int i = 0; i < (int)(sizeof(evs) / sizeof(evs[0])); i++)
        if (evs[i].gen) ev_retire(i);
    pthread_mutex_unlock(&imex_mu);
}
/* Numbers holding one of the test's GPU device files, but libcuda's own. */
static int dev_files(void)
{
    int k = 0;
    for (int f = 3; f < 4096; f++) k += f != ev_libcuda_fd && fcntl(f, F_GETFD) >= 0 && link_is(f, ev_dev);
    return k;
}
/* Freeze thread tid as nvsnap-gpu-suspend does (PTRACE_SEIZE, INTERRUPT)
 * from a helper process for ms, then let it go. -1: ptrace denied. */
static int freeze_for(int tid, int ms)
{
    prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
    int back[2];
    if (pipe2(back, O_CLOEXEC)) return -1;
    pid_t h = fork();
    if (h < 0) return -1;
    if (!h) {
        char b = 'D';
        int st;
        if (ptrace(PTRACE_SEIZE, tid, 0, 0) || ptrace(PTRACE_INTERRUPT, tid, 0, 0) || waitpid(tid, &st, __WALL) != tid) {
            (void)!write(back[1], &b, 1);
            _exit(0);
        }
        usleep(ms * 1000);
        ptrace(PTRACE_DETACH, tid, 0, 0);
        b = 'S';
        (void)!write(back[1], &b, 1);
        _exit(0);
    }
    close(back[1]);
    char b = 0;
    (void)!read(back[0], &b, 1);
    close(back[0]);
    waitpid(h, NULL, 0);
    return b == 'S' ? 0 : -1;
}
/* "evstress": libcuda-like threads (poll, ppoll, ioctl on -1, fresh
 * imports) against retire rounds; an app thread churns its own pipes. */
static volatile int es_stop, es_bad, es_app_lost;
static void *es_user(void *arg)
{
    long id = (long)arg;
    unsigned seed = (unsigned)id * 7919u, hc = 0;
    while (!__atomic_load_n(&es_stop, __ATOMIC_SEQ_CST)) {
        unsigned r = rand_r(&seed);
        if (import_ref.slot < 0 || r % 8 == 0) {
            struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
            struct rm_alloc a = { .hRoot = 100 + (uint32_t)((id * 31 + hc++) % 40), .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2,
                                  .pAllocParms = (uint64_t)(uintptr_t)&fp };
            ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
            continue;
        }
        struct pollfd q = { -1, POLLIN, 0 };
        int k = r % 3, res;
        if (k == 0) res = poll(&q, 1, (int)(r % 3));
        else if (k == 1) {
            struct timespec ts = { 0, (long)(r % 2000) * 1000 };
            res = ppoll(&q, 1, &ts, NULL);
        } else {
            int x = 0;
            res = ioctl(-1, NV_IOC(1, int), &x);
            res = res == 0 ? 0 : 0;
        }
        /* The device is a FIFO nobody writes: no stand-in poll has an event. */
        if (res != 0 && !(res < 0 && errno == EINTR)) __atomic_add_fetch(&es_bad, 1, __ATOMIC_SEQ_CST);
        if (q.fd != -1) __atomic_add_fetch(&es_bad, 1000000, __ATOMIC_SEQ_CST);
    }
    return NULL;
}
static void *es_app(void *arg)
{
    (void)arg;
    int fds[16], n = 0;
    ino_t ino[16];
    unsigned seed = 4242;
    while (!__atomic_load_n(&es_stop, __ATOMIC_SEQ_CST)) {
        for (int i = 0; i < n; i++) {
            struct stat st;
            if (fstat(fds[i], &st) || st.st_ino != ino[i]) __atomic_add_fetch(&es_app_lost, 1, __ATOMIC_SEQ_CST);
        }
        if (n < 16 && rand_r(&seed) % 2) {
            int p[2];
            if (pipe2(p, O_CLOEXEC) == 0) {
                struct stat st;
                fstat(p[0], &st);
                close(p[1]);
                fds[n] = p[0], ino[n++] = st.st_ino;
            }
        } else if (n) {
            int j = rand_r(&seed) % n;
            close(fds[j]);
            fds[j] = fds[--n], ino[j] = ino[n];
        }
        usleep(rand_r(&seed) % 200);
    }
    for (int i = 0; i < n; i++) close(fds[i]);
    return NULL;
}
static void *importer(void *arg)
{
    CUmemGenericAllocationHandle h = 0;
    *(int *)arg = imp_one(&h);
    return NULL;
}

int main(int argc, char **argv)
{
    const char *c = argc > 1 ? argv[1] : "";
    int nokcmp = argc > 2 && !strcmp(argv[2], "nokcmp");
    char rep[512];
    if (nokcmp && deny_kcmp()) return 3;
    if (argc > 2 && deny_env(argv[2])) return 3;
    if (!strcmp(c, "emfile")) {
        /* The review's probe, at 1000 cycles: 96 fds, then the app's pipe2. */
        limit96();
        start_ctl();
        int n0 = settled_count(), bad = 0;
        for (int i = 0; i < 1000 && !bad; i++) {
            CUmemGenericAllocationHandle h = 0;
            if (imp_one(&h)) bad = i + 1;
            else w_release(h);
        }
        cycles_result(n0, bad);
        return 0;
    }
    if (!strcmp(c, "count")) {
        /* The app's fd count after each import (while it is held) and
         * after its release, N times. */
        start_ctl();
        CUmemGenericAllocationHandle h0 = 0;
        if (imp_one(&h0)) return 3;  /* the keeper is up from here on */
        w_release(h0);
        urefs_settle(0);
        int n0 = fdlist(NULL), held_max = n0, held_min = n0, kept = 0;
        for (int i = 0; i < 40; i++) {
            CUmemGenericAllocationHandle h = 0;
            if (imp_one(&h)) return 3;
            int k = fdlist(NULL);
            if (k > held_max) held_max = k;
            if (k < held_min) held_min = k;
            kept += urefs() == 1;
            w_release(h);
            urefs_settle(0);
        }
        printf("before=%d held_max=%d held_min=%d after=%d keeper_held=%d urefs=%d\n", n0, held_max, held_min,
               fdlist(NULL), kept, urefs());
        return 0;
    }
    if (!strcmp(c, "race")) {
        /* The app reuses every number the shim added: once between the
         * import and its release, and again at the drop itself. */
        start_ctl();
        CUmemGenericAllocationHandle h = 0;
        settled_count();  /* no number of a starting thread of the shim in base */
        fdlist(base);
        if (imp_one(&h)) return 3;
        reuse_now();
        reuse_armed = 1;
        w_release(h);  /* the app is done with the import: imps_forget drops it */
        reuse_armed = 0;
        printf("hook_ran=%d reused=%d app_files_lost=%d\n", hook_ran, n_reused, reused_lost());
        return 0;
    }
    if (!strcmp(c, "nokeeper")) {
        start_ctl();
        kset(KS_BROKEN, "test: no keeper");
        int n0 = settled_count();  /* no number of a starting thread of the shim in it */
        CUmemGenericAllocationHandle h = 0;
        if (imp_one(&h)) return 3;
        int n1 = fdlist(NULL);
        refusal(rep, sizeof(rep));
        printf("before=%d held=%d urefs=%d refusal=%s\n", n0, n1, urefs(), rep);
        return 0;
    }
    if (!strcmp(c, "drop")) {
        start_ctl();
        CUmemGenericAllocationHandle h = 0;
        if (imp_one(&h)) return 3;
        int held = urefs();
        w_release(h);
        printf("held=%d after=%d\n", held, urefs_settle(0));
        return 0;
    }
    if (!strcmp(c, "late")) {
        /* This process (the parent) exports e, unregistered (id 0) when
         * the child imports it: the child's "whose" finds no exporter.
         * Then the parent registers it (id 202) and the child's "quiesce"
         * lookup finds it, through the keeper's copy. argv[3] "nokcmp":
         * kcmp denied in the child (the importer) only. */
        start_ctl();
        int e = -1, go[2], back[2], res[2];
        if (w_export(&e, 8, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) || e < 0 || pipe(go) || pipe(back) ||
            pipe(res))
            return 3;
        pthread_mutex_lock(&mu);
        if (n_exps) exps[n_exps - 1].id = 0;
        pthread_mutex_unlock(&mu);
        int child_nokcmp = argc > 3 && !strcmp(argv[3], "nokcmp");
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            if (child_nokcmp && deny_kcmp()) _exit(3);
            start_ctl();
            char o[640], w[512], b;
            int n0 = fdlist(NULL);
            CUmemGenericAllocationHandle h = 0;
            if (w_import(&h, (void *)(uintptr_t)e, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) _exit(3);
            int i = n_imps - 1, peer0 = imps[i].peer, n1 = fdlist(NULL);
            if (write(go[1], "r", 1) != 1 || read(back[0], &b, 1) != 1) _exit(4);
            pthread_mutex_lock(&mu);
            resolve_import(&imps[i]);  /* as "quiesce" does */
            int peer = imps[i].peer;
            unsigned long long key = imps[i].key;
            pthread_mutex_unlock(&mu);
            refusal(w, sizeof(w));
            snprintf(o, sizeof(o), "first_peer=%d found=%d key=%llu before=%d held=%d after=%d urefs=%d refusal=%s",
                     peer0, peer == getppid(), key, n0, n1, fdlist(NULL), urefs_settle(0), w);
            if (write(res[1], o, strlen(o) + 1) < 0) _exit(4);
            _exit(0);
        }
        char b, o[640] = "";
        if (read(go[0], &b, 1) != 1) return 4;
        pthread_mutex_lock(&mu);
        if (n_exps) exps[n_exps - 1].id = 202;
        pthread_mutex_unlock(&mu);
        if (write(back[1], "g", 1) != 1) return 4;
        close(res[1]);
        int st = 0;
        waitpid(k, &st, 0);
        if (read(res[0], o, sizeof(o) - 1) < 0) return 4;
        printf("%s child_status=%d\n", o, st);
        return 0;
    }
    if (!strcmp(c, "expcycles")) {
        /* cuMemCreate, export (the app closes its fd), cuMemRelease. */
        limit96();
        start_ctl();
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                   .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        int n0 = settled_count(), bad = 0;
        for (int i = 0; i < 1000 && !bad; i++) {
            CUmemGenericAllocationHandle h = 0;
            int fd = -1;
            if (w_mem_create(&h, 2 << 20, &pr, 0) || w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) ||
                fd < 0)
                bad = i + 1;
            if (fd >= 0) close(fd);
            if (h) w_release(h);
        }
        cycles_result(n0, bad);
        return 0;
    }
    if (!strcmp(c, "leasecycles")) {
        /* "hold" takes a lease on the sender (this process), "resume"
         * ends it. */
        limit96();
        start_ctl();
        int n0 = settled_count(), bad = 0;
        for (int i = 0; i < 1000 && !bad; i++) {
            if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) bad = i + 1;
            else if (ctl("resume", rep, sizeof(rep)) || strncmp(rep, "ok", 2)) bad = i + 1;
        }
        cycles_result(n0, bad);
        return 0;
    }
    if (!strcmp(c, "forkcycles")) {
        /* A fork child's first use starts its own control thread. The
         * parent's count stays; each child keeps every number it was
         * born with. */
        limit96();
        start_ctl();
        int n0 = settled_count(), bad = 0, kept_bad = 0;
        for (int i = 0; i < 1000 && !bad; i++) {
            pid_t k = fork();
            if (k < 0) { bad = i + 1; break; }
            if (!k) {
                char was[NFD], now[NFD];
                fdlist(was);
                start_ctl();
                fdlist(now);
                for (int f = 0; f < NFD; f++) if (was[f] && !now[f]) _exit(5);
                _exit(0);
            }
            int st = 0;
            if (waitpid(k, &st, 0) != k || !WIFEXITED(st)) bad = i + 1;
            else if (WEXITSTATUS(st) == 5) kept_bad++;
            else if (WEXITSTATUS(st)) bad = i + 1;
        }
        printf("inherited_closed=%d ", kept_bad);
        cycles_result(n0, bad);
        return 0;
    }
    if (!strcmp(c, "leasereuse")) {
        /* A documented limit (R1'): "hold" takes the lease on this
         * process. The app closes the number the shim's lease took in its
         * table and reuses it; "resume" ends the lease. Reports, asserts
         * nothing. */
        start_ctl();
        settled_count();  /* no number of a starting thread of the shim in base */
        fdlist(base);
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        int seen = 0;
        char now[NFD];
        fdlist(now);
        for (int f = 3; f < NFD; f++) seen += now[f] && !base[f] && link_is(f, "anon_inode:[pidfd]");
        reuse_now();
        int r = ctl("resume", rep, sizeof(rep));
        printf("lease_in_app_table=%d reused=%d resume=%d app_files_lost=%d\n", seen, n_reused, r, reused_lost());
        return 0;
    }
    if (!strcmp(c, "listenreuse")) {
        /* A documented limit (R1'): the app closes the number of the shim's
         * listening socket and puts its own listener there; its own client
         * connects to it. Then the control socket's name gets a connection
         * (the tool's). Reports whether the app's client was still the
         * app's to accept. */
        start_ctl();
        usleep(100000);  /* the control thread waits for connections */
        int n = -1;
        struct sockaddr_un me;
        socklen_t ml = sock_addr(getpid(), &me);
        for (int f = 3; n < 0 && f < NFD; f++) {
            struct sockaddr_un a;
            socklen_t al = sizeof(a);
            if (fcntl(f, F_GETFD) >= 0 && !getsockname(f, (struct sockaddr *)&a, &al) && al == ml &&
                !memcmp(&a, &me, ml))
                n = f;
        }
        if (n < 0) { printf("listen_in_app_table=0 app_conn_kept=1\n"); return 0; }
        struct sockaddr_un aa = { .sun_family = AF_UNIX };
        int an = snprintf(aa.sun_path + 1, sizeof(aa.sun_path) - 1, "probe-app.%d", (int)getpid());
        socklen_t al = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + an);
        int a = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (a < 0 || bind(a, (struct sockaddr *)&aa, al) || listen(a, 4)) return 3;
        close(n);
        if (dup2(a, n) != n) return 3;
        close(a);
        int cl = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (cl < 0 || connect(cl, (struct sockaddr *)&aa, al)) return 3;
        int k = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        int poked = k >= 0 && connect(k, (struct sockaddr *)&me, ml) == 0;
        usleep(300000);
        fcntl(n, F_SETFL, O_NONBLOCK);
        int got = accept4(n, NULL, NULL, SOCK_CLOEXEC) >= 0;
        printf("listen_in_app_table=1 poked=%d app_conn_kept=%d\n", poked, got);
        fflush(stdout);
        _exit(0);
    }
    if (!strcmp(c, "peerreuse")) {
        /* A documented limit (R1'): an app thread imports an fd; a peer on
         * this node is asked ("whose") and answers late. Meanwhile another
         * app thread closes every number the shim added and reuses it.
         * Reports, asserts nothing. */
        start_ctl();
        int acc = -1, go = -1;
        pid_t k = fake_peer(&acc, &go);
        if (k < 0) return 3;
        settled_count();  /* no number of a starting thread of the shim in base */
        fdlist(base);
        int ir = -9;
        pthread_t t;
        pthread_create(&t, NULL, importer, &ir);
        char b;
        int asked = read(acc, &b, 1) == 1;
        usleep(50000);  /* the importer waits for the answer */
        if (asked) reuse_now();
        if (write(go, "g", 1) != 1) return 4;
        pthread_join(t, NULL);
        int st = 0;
        waitpid(k, &st, 0);
        printf("asked=%d import=%d reused=%d app_files_lost=%d\n", asked, ir, n_reused, reused_lost());
        return 0;
    }
    if (!strcmp(c, "appowned")) {
        /* The app owns a pipe, a memfd it imports and keeps, /dev/null, a
         * socket pair, an eventfd and an export's fd. Then: import and its
         * release, quiesce, release, resume, open, hold (a lease), resume,
         * lease, a fork whose child uses the shim, open, release. No
         * close, dup2, dup3 or write of the shim's may hit those numbers,
         * and each is the same file at the end (st_dev, st_ino, link). */
        start_ctl();
        settled_count();
        int fds[16], n = 0, p[2], sp2[2];
        if (pipe2(p, O_CLOEXEC) || socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, sp2)) return 3;
        fds[n++] = p[0], fds[n++] = p[1], fds[n++] = sp2[0], fds[n++] = sp2[1];
        fds[n++] = memfd_create("app-import", MFD_CLOEXEC);
        fds[n++] = open("/dev/null", O_RDWR | O_CLOEXEC);
        fds[n++] = eventfd(0, EFD_CLOEXEC);
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                   .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle he = 0, hi = 0;
        int ef = -1;
        if (w_mem_create(&he, 2 << 20, &pr, 0) || w_export(&ef, he, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) || ef < 0)
            return 3;
        fds[n++] = ef;
        struct stat st0[16];
        char l0[16][128];
        for (int i = 0; i < n; i++) {
            if (fds[i] < 0 || fstat(fds[i], &st0[i])) return 3;
            app_owned[fds[i]] = 1;
            char q[64];
            snprintf(q, sizeof(q), "/proc/self/fd/%d", fds[i]);
            ssize_t k = readlink(q, l0[i], sizeof(l0[i]) - 1);
            l0[i][k < 0 ? 0 : k] = 0;
        }
        if (w_import(&hi, (void *)(uintptr_t)fds[4], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) return 3;
        w_release(hi);  /* the import is done with; the app keeps its fd */
        urefs_settle(0);
        const char *cmds[] = { "quiesce", "release", "resume", "open", "hold", "resume", "lease" };
        char all[1024] = "";
        for (size_t i = 0; i < sizeof(cmds) / sizeof(cmds[0]); i++) {
            rep[0] = 0;
            ctl(cmds[i], rep, sizeof(rep));
            size_t k = strlen(all);
            snprintf(all + k, sizeof(all) - k, "%s%s:%.24s", k ? "|" : "", cmds[i], rep);
        }
        pid_t k = fork();
        if (!k) {
            start_ctl();
            char r2[128];
            ctl("tids", r2, sizeof(r2));
            _exit(touched ? 7 : 0);
        }
        int cst = -1;
        if (k > 0) waitpid(k, &cst, 0);
        ctl("open", rep, sizeof(rep));
        w_release(he);
        int changed = 0;
        for (int i = 0; i < n; i++) {
            struct stat s1;
            char q[64], l1[128];
            snprintf(q, sizeof(q), "/proc/self/fd/%d", fds[i]);
            ssize_t r = readlink(q, l1, sizeof(l1) - 1);
            l1[r < 0 ? 0 : r] = 0;
            if (fstat(fds[i], &s1) || s1.st_dev != st0[i].st_dev || s1.st_ino != st0[i].st_ino || strcmp(l1, l0[i]))
                changed++;
        }
        sp(all);
        printf("app_fds=%d touched=%d touched_fd=%d how=%s changed=%d child_status=%d steps=%s\n", n, touched,
               touched_fd, touched_how[0] ? touched_how : "none", changed, cst, all);
        return 0;
    }
    if (!strcmp(c, "fulltable") || !strcmp(c, "burst")) {
        /* argv[2]: none, nogetfd or rtd; argv[3]: import or export.
         * fulltable: the app's table is full at the moment it imports or
         * exports (a sender's socket: EMFILE in its copy of the table),
         * then the app frees its fds. burst: five handoffs while the
         * earlier senders are still closing their copies (a slow close,
         * held by the hook): the fifth is refused at once (KSEND_MAX).
         * Then: the keeper's state; "void 0" and "quiesce" while the
         * object lives; and both again once it is released and the app
         * has freed its fds. */
        /* "mapped": the export is of an allocation mapped first, so it has
         * an id (its record outlives the allocation; the refusal must
         * not). */
        int imp = argc > 3 && !strcmp(argv[3], "import"), burst = !strcmp(c, "burst");
        int mapped = argc > 3 && !strcmp(argv[3], "mapped");
        const CUdeviceptr va0 = 0x7f0000000000ULL;
        extern int stub_map_ok;  /* the stub driver maps only when told to */
        if (mapped) stub_map_ok = 1;
        limit96();
        start_ctl();
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                   .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        { CUmemGenericAllocationHandle h = 0; int fd = -1;  /* the keeper up first */
          if (w_mem_create(&h, 2 << 20, &pr, 0) || w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 3;
          close(fd); w_release(h); }
        for (int i = 0; i < 3000 && __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST); i++) usleep(1000);
        settled_count();
        int nobj = burst ? 5 : 1, fds[8], xs[8], fill[128], nf = 0;
        CUmemGenericAllocationHandle hs[8] = { 0 };
        CUresult r = CUDA_SUCCESS;
        for (int i = 0; i < nobj; i++) fds[i] = xs[i] = -1;
        if (burst) __atomic_store_n(&ksend_hold, 1, __ATOMIC_SEQ_CST);
        else {
            if (imp && (xs[0] = memfd_create("peer-export", MFD_CLOEXEC)) < 0) return 3;
            for (;;) { int f = open("/dev/null", O_RDONLY | O_CLOEXEC); if (f < 0) break; fill[nf++] = f; }
            if (!imp && nf) close(fill[--nf]);  /* a slot for the driver's fd */
        }
        for (int i = 0; i < nobj; i++) {
            CUresult ri;
            if (imp) {
                if (xs[i] < 0 && (xs[i] = memfd_create("peer-export", MFD_CLOEXEC)) < 0) return 3;
                ri = w_import(&hs[i], (void *)(uintptr_t)xs[i], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
            } else {
                if (w_mem_create(&hs[i], 2 << 20, &pr, 0)) return 3;
                if (mapped && w_map(va0 + i * (4UL << 20), 2 << 20, 0, hs[i], 0)) return 3;
                ri = w_export(&fds[i], hs[i], CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
            }
            if (ri) r = ri;
        }
        while (nf) close(fill[--nf]);
        __atomic_store_n(&ksend_hold, 0, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 3000 && __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST); i++) usleep(1000);
        char v1[256] = "", q1[256] = "", v2[256] = "", q2[256] = "", r3[256];
        int kept = 0;
        pthread_mutex_lock(&klmu);
        for (int i = 0; i < n_krefs; i++) kept += krefs[i].kind == (imp ? 'u' : 'e');
        pthread_mutex_unlock(&klmu);
        const char *ks = kstate_name[kget()];
        ctl("void 0", v1, sizeof(v1));
        ctl("hold", r3, sizeof(r3)), ctl("quiesce", q1, sizeof(q1)), ctl("resume", r3, sizeof(r3));
        /* the app is done with them, and frees its fds */
        int ids = 0;
        pthread_mutex_lock(&mu);
        for (int i = 0; i < n_exps; i++) ids += exps[i].id != 0 && exps[i].slot < 0;
        pthread_mutex_unlock(&mu);
        for (int i = 0; i < nobj; i++) {
            if (fds[i] >= 0) close(fds[i]);
            if (mapped) w_unmap(va0 + i * (4UL << 20), 2 << 20);
            if (hs[i]) w_release(hs[i]);
            if (xs[i] >= 0) close(xs[i]);
        }
        urefs_settle(0);
        ctl("void 0", v2, sizeof(v2));
        ctl("hold", r3, sizeof(r3)), ctl("quiesce", q2, sizeof(q2)), ctl("resume", r3, sizeof(r3));
        sp(v1), sp(q1), sp(v2), sp(q2);
        printf("unkept_with_id=%d ", ids);
        printf("call=%d kept=%d kstate=%s kstate_after=%s refused_all=%d void1=%.150s quiesce1=%.150s void2=%.60s "
               "quiesce2=%.60s\n", r, kept, ks, kstate_name[kget()], __atomic_load_n(&khand_refused, __ATOMIC_SEQ_CST),
               v1, q1, v2, q2);
        return 0;
    }
    if (!strcmp(c, "rawkeeper")) {
        /* _Fork: no atfork handler runs in the child, which inherits the
         * parent's keeper state (KS_UP, its keeper's tid) but no keeper
         * thread. The child's first export and import must start a keeper
         * of its own and be kept at once, never wait for the parent's
         * keeper and break (review of b18bf8b55, item 2). */
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } };
        CUmemGenericAllocationHandle h = 0, h2 = 0, hi = 0;
        int fd = -1, res[2];
        start_ctl();
        if (w_mem_create(&h, 2 << 20, &pr, 0) || w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0) || fd < 0)
            return 3;
        const char *pks = kstate_name[kget()];
        pid_t ptid = __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST);
        if (pipe(res)) return 3;
        /* The parent's threads idle first: a _Fork child inherits any lock
         * one held (glibc's included), with no handler to free it. */
        for (int i = 0; i < 3000 && (__atomic_load_n(&ksenders, __ATOMIC_SEQ_CST) ||
                                     __atomic_load_n(&kwhosers, __ATOMIC_SEQ_CST)); i++)
            usleep(1000);
        settled_count();
        extern pid_t _Fork(void);
        pid_t k = _Fork();
        if (k < 0) return 3;
        if (!k) {
            close(res[0]);
            const char *inh = kstate_name[kstate];  /* as inherited: read before any shim entry resets it */
            int fd2 = -1;
            double t0 = now_s();
            int er = w_mem_create(&h2, 2 << 20, &pr, 0) || w_export(&fd2, h2, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
            double t_exp = now_s() - t0;
            int ekept = 0;
            pthread_mutex_lock(&mu);
            for (int i = 0; i < n_exps; i++) ekept += exps[i].h == h2 && exps[i].slot >= 0;
            pthread_mutex_unlock(&mu);
            t0 = now_s();
            int ir = imp_one(&hi);
            double t_imp = now_s() - t0;
            int ukept = urefs_settle(1);
            pid_t ctid = __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST);
            char o[320];
            snprintf(o, sizeof(o), "child_inherited_kstate=%s child_export=%d child_export_kept=%d child_export_secs=%.1f "
                     "child_import=%d child_import_kept=%d child_import_secs=%.1f child_kstate=%s child_keeper_own=%d "
                     "child_refused=%d", inh, er, ekept, t_exp, ir, ukept, t_imp, kstate_name[kget()],
                     ctid != 0 && ctid != ptid && keeper_is_it(), __atomic_load_n(&khand_refused, __ATOMIC_SEQ_CST));
            if (write(res[1], o, strlen(o) + 1) < 0) _exit(4);
            _exit(0);
        }
        close(res[1]);
        char o[320] = "";
        int st = 0;
        /* A child that hangs is killed and reported, never left running. */
        struct pollfd pw = { res[0], POLLIN, 0 };
        if (poll(&pw, 1, 30000) != 1) {
            kill(k, SIGKILL);
            waitpid(k, &st, 0);
            printf("parent_kstate=%s child_status=hung\n", pks);
            return 0;
        }
        if (read(res[0], o, sizeof(o) - 1) < 0) return 4;
        waitpid(k, &st, 0);
        printf("parent_kstate=%s %s child_status=%d parent_kstate_after=%s\n", pks, o, st, kstate_name[kget()]);
        return 0;
    }
    if (!strcmp(c, "rawfork")) {
        /* _Fork: no atfork handler runs in the child. The parent holds a
         * lease. The child closes everything it inherited (close_range,
         * no exec), puts its own pipe at the lease's old number, then
         * uses the shim: a "hold" and "resume" on itself. Its pipe must
         * stay, and its control plane answer. (The review's probe.) */
        start_ctl();
        settled_count();
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        int lnum = lease_fd, res[2];
        if (lnum < 0 || pipe(res)) return 3;
        /* The parent's threads idle first (see "rawkeeper"). */
        for (int i = 0; i < 3000 && (__atomic_load_n(&ksenders, __ATOMIC_SEQ_CST) ||
                                     __atomic_load_n(&kwhosers, __ATOMIC_SEQ_CST)); i++)
            usleep(1000);
        settled_count();
        extern pid_t _Fork(void);
        pid_t k = _Fork();
        if (k < 0) return 3;
        if (!k) {
            int inherited = fcntl(lnum, F_GETFD) >= 0;
            int w = dup2(res[1], 200);
            syscall(SYS_close_range, 3U, 199U, 0U);
            int p[2];
            if (w < 0 || pipe2(p, O_CLOEXEC)) _exit(3);
            int mine = p[0] == lnum ? p[0] : p[1] == lnum ? p[1] : -1;
            for (int x = 0; mine < 0 && x >= 0;) { x = dup(p[0]); if (x == lnum) mine = x; else if (x > lnum) break; }
            struct stat s0;
            if (mine < 0 || fstat(mine, &s0)) _exit(3);
            start_ctl();
            char r1[128] = "", r2[128] = "";
            ctl("hold", r1, sizeof(r1));
            ctl("resume", r2, sizeof(r2));
            struct stat s1;
            int kept = fstat(mine, &s1) == 0 && s1.st_ino == s0.st_ino && s1.st_dev == s0.st_dev;
            sp(r1);
            char o[256];
            snprintf(o, sizeof(o), "child_inherited_lease_open=%d app_file_at=%d child_app_file_kept=%d child_hold=%.20s "
                     "child_resume_ok=%d", inherited, mine, kept, r1, !strncmp(r2, "ok", 2));
            if (write(w, o, strlen(o) + 1) < 0) _exit(4);
            _exit(0);
        }
        close(res[1]);
        char o[256] = "";
        int st = 0;
        /* A child that hangs is killed and reported, never left running. */
        struct pollfd pw = { res[0], POLLIN, 0 };
        if (poll(&pw, 1, 30000) != 1) {
            kill(k, SIGKILL);
            waitpid(k, &st, 0);
            ctl("resume", rep, sizeof(rep));
            printf("lease_num=%d child_status=hung\n", lnum);
            return 0;
        }
        if (read(res[0], o, sizeof(o) - 1) < 0) return 4;
        waitpid(k, &st, 0);
        ctl("resume", rep, sizeof(rep));
        printf("lease_num=%d %s child_status=%d\n", lnum, o, st);
        return 0;
    }
    if (!strcmp(c, "forkexeccycles")) {
        /* A fork child that uses the shim (an import), then execs a shell
         * that counts its own fds: the exec'd image inherits none of the
         * shim's (only stdio and its own directory, 4). */
        limit96();
        start_ctl();
        int n0 = settled_count(), bad = 0, leaked = 0;
        for (int i = 0; i < 1000 && !bad; i++) {
            pid_t k = fork();
            if (k < 0) { bad = i + 1; break; }
            if (!k) {
                CUmemGenericAllocationHandle h = 0;
                if (imp_one(&h)) _exit(6);
                execl("/bin/sh", "sh", "-c", "[ \"$(ls /proc/self/fd | wc -l)\" -le 4 ] || exit 5", (char *)NULL);
                _exit(9);
            }
            int st = 0;
            if (waitpid(k, &st, 0) != k || !WIFEXITED(st)) bad = i + 1;
            else if (WEXITSTATUS(st) == 5) leaked++;
            else if (WEXITSTATUS(st)) bad = i + 1;
        }
        printf("exec_saw_extra_fds=%d ", leaked);
        cycles_result(n0, bad);
        return 0;
    }
    if (!strcmp(c, "quiescecycles")) {
        /* hold, quiesce, resume; with an export the app keeps, and an
         * import of an exporter no one knows released before each. */
        limit96();
        start_ctl();
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                   .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        int n0 = settled_count(), bad = 0;  /* before the export: its fd is closed at the end */
        CUmemGenericAllocationHandle he = 0;
        int ef = -1;
        if (w_mem_create(&he, 2 << 20, &pr, 0) || w_export(&ef, he, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 3;
        char why[160] = "";
        for (int i = 0; i < 1000 && !bad; i++) {
            CUmemGenericAllocationHandle h = 0;
            if (imp_one(&h)) { bad = i + 1; break; }
            w_release(h);
            if (ctl("hold", rep, sizeof(rep)) || ctl("quiesce", rep, sizeof(rep)) || strncmp(rep, "ok", 2))
                bad = i + 1, snprintf(why, sizeof(why), "%s", rep);
            ctl("resume", rep, sizeof(rep));
        }
        close(ef);
        w_release(he);
        sp(why);
        printf("why=%s kstate=%s ", why[0] ? why : "none", kstate_name[kget()]);
        cycles_result(n0, bad);
        return 0;
    }
    if (!strcmp(c, "evreuse")) {
        /* After a restore libcuda waits on an import event of the shim's
         * (its own fd is -1). "release" closes the event; the app opens a
         * pipe that lands at its number and writes to it; then libcuda's
         * thread waits on its event again (poll, ioctl on -1). Nothing of
         * it may reach the app's pipe. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        settled_count();
        pthread_t t;
        pthread_create(&t, NULL, ev_thread, NULL);
        ev_wait_stage(1);
        int e = ev_num, e_open = e >= 0 && fcntl(e, F_GETFD) >= 0;
        char q[256] = "", r[256] = "";
        ctl("quiesce", q, sizeof(q));
        ctl("release", r, sizeof(r));
        int closed = e >= 0 && fcntl(e, F_GETFD) < 0;
        int p[2] = { -1, -1 }, mine = -1;
        for (int i = 0; i < 64 && mine < 0; i++) {
            if (pipe2(p, O_CLOEXEC)) return 3;
            mine = p[0] == e ? p[0] : p[1] == e ? p[1] : -1;
        }
        int w = mine == p[0] ? p[1] : p[0];
        struct stat s0;
        if (mine < 0 || fstat(mine, &s0)) { printf("app_pipe_at_event=0\n"); return 3; }
        if (mine == p[1]) { printf("app_pipe_at_event=write_end\n"); return 3; }
        if (write(w, "abc", 3) != 3) return 3;
        /* Another client's import makes a new event, in the slot the
         * released one had: the waiting thread's reference is stale and
         * must not reach it either. */
        struct rm_fabric_import fp2 = { .pOsEvent = (uint64_t)-1 };
        struct rm_alloc a2 = { .hRoot = 8, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2,
                               .pAllocParms = (uint64_t)(uintptr_t)&fp2 };
        ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a2);
        int e2 = (int)(long long)fp2.pOsEvent;
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        ev_wait_stage(3);
        pthread_join(t, NULL);
        struct stat s1;
        char got[8] = "";
        int same = fstat(mine, &s1) == 0 && s1.st_ino == s0.st_ino && s1.st_dev == s0.st_dev;
        ssize_t k = read(mine, got, sizeof(got) - 1);
        got[k < 0 ? 0 : k] = 0;
        ctl("resume", r, sizeof(r));
        sp(q);
        printf("import_status=%d event=%d event_open=%d released_closed=%d app_pipe=%d poll=%d ioctl=%d seen_fd=%d "
               "pipe_same=%d pipe_data=%s quiesce=%.20s new_event=%d new_slot=%d\n", ev_import_status, e, e_open, closed, mine,
               ev_poll, ev_ioctl, ev_seen_fd, same, got[0] ? got : "none", q, e2, import_ref.slot);
        return 0;
    }
    if (!strcmp(c, "imexresub")) {
        /* libcuda creates a root client on its device file (the shim
         * subscribes it in that call), later closes that file, and the app
         * opens a pipe at its number. "load" then has the root clients
         * subscribed again: never on the app's pipe, and on the fd of
         * libcuda's next call that names the client. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        snprintf(imex_path, sizeof(imex_path), "%s/nvidia0", dir);  /* the channel: any file */
        int d1 = ev_libcuda_fd;
        struct rm_alloc a = { .hClass = NV01_ROOT_CLIENT, .hObjectNew = 0x55 };
        ioctl(d1, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
        int at_create = n_sub == 1 && sub_fds[0] == d1;
        close(d1);
        int p[2];
        if (pipe2(p, O_CLOEXEC)) return 3;
        int mine = p[0] == d1 ? p[0] : p[1] == d1 ? p[1] : -1;
        if (mine < 0) { printf("app_pipe_at_number=0\n"); return 3; }
        int before = n_sub;
        imex_resubscribe();  /* as "load" does */
        int at_load_on_pipe = 0;
        for (int i = before; i < n_sub; i++) at_load_on_pipe += sub_fds[i] == mine;
        int after_load = n_sub - before;
        char f[96];
        snprintf(f, sizeof(f), "%s/nvidia0", dir);
        int d2 = open(f, O_RDWR | O_CLOEXEC);
        while (d2 >= 0 && d2 <= mine) d2 = fcntl(d2, F_DUPFD_CLOEXEC, mine + 1);
        ev_libcuda_fd = d2;
        struct rm_control cc = { 0x55, 0x55, 0x1234, 0, 0, 0, 0 };
        int b2 = n_sub;
        ioctl(d2, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &cc);  /* libcuda's next call on the client */
        int on_next = n_sub - b2 == 1 && sub_fds[b2] == d2;
        int b3 = n_sub;
        ioctl(d2, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &cc);
        printf("at_create=%d load_subscribes_on_app_pipe=%d load_subscribes_at_once=%d on_next_call=%d again_after=%d\n",
               at_create, at_load_on_pipe, after_load, on_next, n_sub - b3);
        return 0;
    }
    if (!strcmp(c, "evheld")) {
        /* libcuda's thread is using its import event (held in ev_use) when
         * "release" comes: the release neither waits nor refuses; the
         * event's number holds a signalled eventfd of the shim's until the
         * use ends, and the use's end closes it. The call answers as on
         * fd -1. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        pthread_t t;
        pthread_create(&t, NULL, ev_thread, NULL);
        ev_wait_stage(1);
        int e = ev_num;
        ev_hold = 1;
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        for (int i = 0; !ev_in && i < 5000; i++) usleep(1000);
        char q[256] = "", r1[256] = "", r3[256];
        ctl("quiesce", q, sizeof(q));
        double t0 = now_s();
        ctl("release", r1, sizeof(r1));
        double dt = now_s() - t0;
        int during = e >= 0 && fcntl(e, F_GETFD) >= 0 && link_is(e, "anon_inode:[eventfd]");
        ev_hold = 0;
        ev_wait_stage(3);
        pthread_join(t, NULL);
        int closed_after = e >= 0 && fcntl(e, F_GETFD) < 0;
        ctl("resume", r3, sizeof(r3));
        sp(r1);
        printf("event=%d held=%d release1=%.70s secs=%.2f during_eventfd=%d closed_after=%d poll=%d ioctl=%d\n", e,
               ev_in, r1, dt, during, closed_after, ev_poll, ev_ioctl);
        return 0;
    }
    if (!strcmp(c, "evfreeze")) {
        /* libcuda's thread waits in ppoll on its import event (a FIFO here:
         * never readable). The tool freezes it (PTRACE_SEIZE, INTERRUPT, as
         * nvsnap-gpu-suspend does), "release" runs, the thread is let go
         * (its ppoll restarts, reading the number again). The release is
         * prompt and ok; the number is the shim's eventfd while the thread
         * is frozen, and is closed once it wakes; the app then reuses it
         * for a pipe, which stays untouched; the thread's ppoll answers as
         * on fd -1 (0 after its 4 s, no event). */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup_as(dir, 1)) return 3;
        start_ctl();
        settled_count();
        pthread_t t;
        pthread_create(&t, NULL, evp_thread, NULL);
        ev_wait_stage(1);
        int e = ev_num;
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        usleep(300000);  /* in ppoll */
        char q[256] = "", r1[256] = "", r3[256];
        ctl("quiesce", q, sizeof(q));
        prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
        int go[2], back[2];
        if (pipe2(go, O_CLOEXEC) || pipe2(back, O_CLOEXEC)) return 3;
        pid_t h = fork();
        if (h < 0) return 3;
        if (!h) {
            char b = 'D';
            int st, tid = evp_tid;
            if (ptrace(PTRACE_SEIZE, tid, 0, 0) || ptrace(PTRACE_INTERRUPT, tid, 0, 0) ||
                waitpid(tid, &st, __WALL) != tid) {
                (void)!write(back[1], &b, 1);
                _exit(0);
            }
            b = 'S';
            (void)!write(back[1], &b, 1);
            (void)!read(go[0], &b, 1);
            ptrace(PTRACE_DETACH, tid, 0, 0);
            b = 'R';
            (void)!write(back[1], &b, 1);
            _exit(0);
        }
        char b = 0;
        if (read(back[0], &b, 1) != 1 || b != 'S') {
            waitpid(h, NULL, 0);
            ev_wait_stage(3);
            pthread_join(t, NULL);
            ctl("resume", r3, sizeof(r3));
            printf("ptrace=denied\n");
            return 0;
        }
        double t0 = now_s();
        ctl("release", r1, sizeof(r1));
        double dt = now_s() - t0;
        int frozen_eventfd = e >= 0 && fcntl(e, F_GETFD) >= 0 && link_is(e, "anon_inode:[eventfd]");
        if (write(go[1], &b, 1) != 1 || read(back[0], &b, 1) != 1) return 4;
        double t1 = now_s();
        waitpid(h, NULL, 0);
        int closed = 0;
        for (int i = 0; i < 2000 && !(closed = fcntl(e, F_GETFD) < 0); i++) usleep(1000);
        double thaw_ms = (now_s() - t1) * 1000;
        int p[2] = { -1, -1 }, mine = -1;
        for (int i = 0; closed && i < 64 && mine < 0; i++) {
            if (pipe2(p, O_CLOEXEC)) return 3;
            mine = p[0] == e ? p[0] : p[1] == e ? p[1] : -1;
        }
        int w = mine == p[0] ? p[1] : p[0];
        struct stat s0, s1;
        if (mine < 0 || mine == p[1] || fstat(mine, &s0) || write(w, "abc", 3) != 3) {
            printf("ptrace=ok release=%.60s app_pipe_at_event=0 closed=%d\n", r1, closed);
            return 3;
        }
        ev_wait_stage(3);
        pthread_join(t, NULL);
        char got[8] = "";
        int same = fstat(mine, &s1) == 0 && s1.st_ino == s0.st_ino && s1.st_dev == s0.st_dev;
        ssize_t k = read(mine, got, sizeof(got) - 1);
        got[k < 0 ? 0 : k] = 0;
        ctl("resume", r3, sizeof(r3));
        sp(r1);
        printf("ptrace=ok import_status=%d event=%d release=%.60s secs=%.2f frozen_eventfd=%d closed_after_thaw=%d "
               "thaw_ms=%.0f app_pipe=%d thread_r=%d thread_revents=%d thread_fd=%d thread_secs=%.1f pipe_same=%d "
               "pipe_data=%s\n", ev_import_status, e, r1, dt, frozen_eventfd, closed, thaw_ms, mine, evp_r,
               evp_revents, evp_fd, evp_secs, same, got[0] ? got : "none");
        return 0;
    }
    if (!strcmp(c, "evcycles")) {
        /* 1000 times: libcuda's thread holds a use of its event when
         * "release" comes; the release must answer ok at once, and the
         * event be closed once the use ends. The app's fd count after is
         * the one before. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        int n0 = settled_count(), bad = 0, left = 0;
        double worst = 0;
        char q[256], r[256], r3[256];
        for (int i = 0; i < 1000; i++) {
            __atomic_store_n(&ev_stage, 0, __ATOMIC_SEQ_CST);
            ev_in = 0;
            pthread_t t;
            if (pthread_create(&t, NULL, ev_thread, NULL)) return 3;
            ev_wait_stage(1);
            int e = ev_num;
            /* The event's file, so a number reused once it is closed (a
             * connection the control thread accepted) is not counted. */
            struct stat es;
            int ev_known = e >= 0 && fstat(e, &es) == 0;
            ev_hold = 1;  /* the wait's use, not the import's */
            __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
            for (int k = 0; !ev_in && k < 5000; k++) usleep(100);
            ctl("quiesce", q, sizeof(q));
            double t0 = now_s();
            ctl("release", r, sizeof(r));
            double dt = now_s() - t0;
            if (dt > worst) worst = dt;
            if (strncmp(r, "ok released", 11) || !ev_in) bad++;
            ev_hold = 0;
            ev_wait_stage(3);
            pthread_join(t, NULL);
            struct stat es2;
            left += ev_known && fstat(e, &es2) == 0 && es2.st_dev == es.st_dev && es2.st_ino == es.st_ino;
            ctl("resume", r3, sizeof(r3));
        }
        int n1 = settled_count();
        printf("cycles_failed=%d events_left_open=%d worst_release_secs=%.2f before=%d after=%d\n", bad, left, worst, n0, n1);
        return 0;
    }
    if (!strcmp(c, "leasefork")) {
        /* An ordinary app: the control thread ends a lease ("resume" after
         * "hold"); between its close of the lease pidfd and anything after
         * it, an app thread opens a pipe (it lands at the freed number) and
         * another forks. The child's atfork handler must not close the
         * app's pipe. (The review's probe of 35c526d73.) */
        start_ctl();
        settled_count();
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        fr_num = lease_fd;
        after_close = fr_after_close;
        fr_armed = 1;  /* only that number, only on the control thread */
        pthread_t t;
        pthread_create(&t, NULL, send_cmd, "resume");  /* the control thread closes it (ctl_thread) */
        int r = fr_fork_check("lease");
        pthread_join(t, NULL);
        return r;
    }
    if (!strcmp(c, "listenfork")) {
        /* start_ctl fails (its name is taken: bind EADDRINUSE) and closes
         * the control socket it made; between that close and anything
         * after it, the app opens a pipe there and forks. */
        struct sockaddr_un a;
        socklen_t len = sock_addr(getpid(), &a);
        int squat = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        if (squat < 0 || bind(squat, (struct sockaddr *)&a, len)) return 3;
        settled_count();
        after_close = fr_after_close;
        fr_armed = 1;
        pthread_t t;
        pthread_create(&t, NULL, start_ctl_thread, NULL);
        int r = fr_fork_check("listen");
        pthread_join(t, NULL);
        printf("listen_fd_after=%d\n", listen_fd);
        return r;
    }
    if (!strcmp(c, "forkchild")) {
        /* The child forgets the parent's listener and lease. A pipe at
         * the old listener's number must survive the child's first use
         * of the shim, and its own control socket must answer. */
        start_ctl();
        settled_count();
        fdlist(base);
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        int lf = listen_fd, lp = -1, res[2];
        char now[NFD];
        fdlist(now);
        for (int f = 3; f < NFD; f++) if (now[f] && !base[f] && link_is(f, "anon_inode:[pidfd]")) lp = f;
        if (lf < 0 || lp < 0 || pipe(res)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            int reset = listen_fd == -1 && lease_fd == -1 && !lease_pid;
            int cloexec = fcntl(lf, F_GETFD) == FD_CLOEXEC && fcntl(lp, F_GETFD) == FD_CLOEXEC;
            int p[2];
            if (pipe2(p, O_CLOEXEC)) _exit(3);
            if (p[0] != lf) { dup2(p[0], lf); close(p[0]); }
            start_ctl();
            char r2[128] = "";
            int answered = ctl("tids", r2, sizeof(r2)) == 0 && !strncmp(r2, "ok tids", 7);
            char o[128];
            snprintf(o, sizeof(o), "child_reset=%d child_cloexec=%d child_pipe_kept=%d child_ctl=%d",
                     reset, cloexec, is_pipe(lf), answered);
            if (write(res[1], o, strlen(o) + 1) < 0) _exit(4);
            _exit(0);
        }
        char o[128] = "";
        int st = 0;
        waitpid(k, &st, 0);
        close(res[1]);
        if (read(res[0], o, sizeof(o) - 1) < 0) return 4;
        int r = ctl("resume", rep, sizeof(rep));
        printf("%s child_status=%d parent_ctl=%d\n", o, st, r == 0 && !strncmp(rep, "ok", 2));
        return 0;
    }
    if (!strcmp(c, "evwindow")) {
        /* "release" retires an event while a libcuda thread holds a use
         * (in ev_use, about to poll: the wake goes to its number), and
         * pauses after the wake is in place, before its own use ends.
         * Then a second thread of that event starts poll(-1, 1000 ms), as
         * a running app's may (release comes before the freeze). Each
         * answers as on fd -1: 0 after its timeout, no POLLIN (review of
         * 118d552af, G1). */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup_as(dir, 1)) return 3;
        start_ctl();
        struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
        struct rm_alloc a = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
        ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
        static struct { int slot; unsigned gen; } w;
        static volatile int p_r = -9, p_rev = -9, h_r = -9, h_rev = -9, wake_seen = -1;
        static volatile double p_secs;
        static int e;
        e = (int)(long long)fp.pOsEvent;
        w.slot = import_ref.slot, w.gen = import_ref.gen;
        void *holder(void *arg) {
            (void)arg;
            import_ref.slot = w.slot, import_ref.gen = w.gen;
            struct pollfd q = { -1, POLLIN, 0 };
            h_r = poll(&q, 1, 1000);  /* held in ev_use (ev_hold) until the window is done */
            h_rev = q.revents;
            return NULL;
        }
        void *poller(void *arg) {
            (void)arg;
            import_ref.slot = w.slot, import_ref.gen = w.gen;
            ev_nohold = 1;
            for (int i = 0; !win_go && i < 5000; i++) usleep(1000);
            wake_seen = link_is(e, "anon_inode:[eventfd]");
            struct pollfd q = { -1, POLLIN, 0 };
            double t0 = now_s();
            p_r = poll(&q, 1, 1000);
            p_secs = now_s() - t0;
            p_rev = q.revents;
            win_done = 1;
            return NULL;
        }
        pthread_t th, tp;
        ev_hold = 1;
        pthread_create(&th, NULL, holder, NULL);
        for (int i = 0; !ev_in && i < 5000; i++) usleep(1000);
        pthread_create(&tp, NULL, poller, NULL);
        win_armed = 1;
        retire_all();
        pthread_join(tp, NULL);
        ev_hold = 0;
        pthread_join(th, NULL);
        printf("event=%d wake_at_number=%d poll=%d revents=%#x secs=%.2f holder_poll=%d holder_revents=%#x closed_after=%d\n",
               e, wake_seen, p_r, p_rev, p_secs, h_r, h_rev, fcntl(e, F_GETFD) < 0);
        return 0;
    }
    if (!strcmp(c, "evstress")) {
        /* argv[2] rounds, argv[3] users: retire rounds against
         * libcuda-like threads and an app thread, under 96 fds. */
        int rounds = argc > 2 ? atoi(argv[2]) : 1000, nu = argc > 3 ? atoi(argv[3]) : 4;
        limit96();
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup_as(dir, 1)) return 3;
        start_ctl();
        int n0 = settled_count();
        pthread_t u[16], a;
        for (long i = 0; i < nu; i++) pthread_create(&u[i], NULL, es_user, (void *)i);
        pthread_create(&a, NULL, es_app, NULL);
        unsigned seed = 99;
        for (int i = 0; i < rounds; i++) {
            usleep(rand_r(&seed) % 1000);
            retire_all();
        }
        __atomic_store_n(&es_stop, 1, __ATOMIC_SEQ_CST);
        for (int i = 0; i < nu; i++) pthread_join(u[i], NULL);
        pthread_join(a, NULL);
        retire_all();
        int left = 0;
        for (int i = 0; i < 16; i++) left += evs[i].gen && evs[i].fd >= 0;
        int n1 = settled_count(), wake = 0;
        for (int f = 3; f < 96; f++) wake += fcntl(f, F_GETFD) >= 0 && link_is(f, "anon_inode:[eventfd]");
        int p[2], ok = pipe2(p, O_CLOEXEC) == 0;
        printf("rounds=%d false_results=%d app_lost=%d events_left_open=%d before=%d after=%d wake_fds=%d pipe2=%d\n",
               rounds, es_bad, es_app_lost, left, n0, n1, wake, ok);
        return 0;
    }
    if (!strcmp(c, "evfull")) {
        /* The external review's shape (P1): one waiter in ppoll on its
         * event, two idle events, and an app table with room for only the
         * control connection when "release" comes. The release must not
         * answer ok with a GPU device file left at an event's number. */
        limit96();
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup_as(dir, 1)) return 3;
        start_ctl();
        pthread_t t;
        pthread_create(&t, NULL, evp_thread, NULL);  /* the waiter's event first: slot 0, retired first */
        ev_wait_stage(1);
        int e = ev_num;
        for (uint32_t h = 8; h <= 9; h++) {  /* two idle events: this thread's, no use held */
            struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
            struct rm_alloc a = { .hRoot = h, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
            ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
        }
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        usleep(300000);  /* in ppoll */
        char q[256] = "", r[256] = "", r3[256];
        ctl("quiesce", q, sizeof(q));
        int fill[128], nf = 0;
        while (nf < 128 && (fill[nf] = open("/dev/null", O_RDONLY | O_CLOEXEC)) >= 0) nf++;
        close(fill[--nf]), close(fill[--nf]);  /* room for the request's socket and its accept */
        ctl("release", r, sizeof(r));
        int at_release = dev_files(), wake = link_is(e, "anon_inode:[eventfd]");
        for (int i = 0; i < nf; i++) close(fill[i]);
        ev_wait_stage(3);
        pthread_join(t, NULL);
        ctl("resume", r3, sizeof(r3));
        sp(r), sp(q);
        printf("event=%d quiesce=%.20s release=%.90s dev_files_at_release=%d wake_at_waiters_number=%d thread_r=%d "
               "thread_revents=%d dev_files_after=%d\n", e, q, r, at_release, wake, evp_r, evp_revents, dev_files());
        return 0;
    }
    if (!strcmp(c, "evrelfreeze")) {
        /* argv[2] freeze|nofreeze. libcuda's thread is inside the kernel's
         * ppoll (4 s) on its event, not frozen, when "release" comes (the
         * tool's order: release, then the freeze). The release answers ok
         * at once and the wake is at the number. With "freeze", the tool's
         * freeze (PTRACE_INTERRUPT) and thaw follow; either way the call
         * answers as on fd -1: 0 after its 4 s, no POLLIN, fd -1, and the
         * number is closed when it returns. */
        int fz = argc > 2 && !strcmp(argv[2], "freeze");
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup_as(dir, 1)) return 3;
        start_ctl();
        pthread_t t;
        pthread_create(&t, NULL, evp_thread, NULL);
        ev_wait_stage(1);
        int e = ev_num;
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        usleep(300000);  /* in ppoll */
        char q[256] = "", r[256] = "", r3[256];
        ctl("quiesce", q, sizeof(q));
        double t0 = now_s();
        ctl("release", r, sizeof(r));
        double dt = now_s() - t0;
        int wake = link_is(e, "anon_inode:[eventfd]"), froze = fz ? freeze_for(evp_tid, 300) : 1;
        ev_wait_stage(3);
        pthread_join(t, NULL);
        ctl("resume", r3, sizeof(r3));
        sp(r);
        printf("mode=%s froze=%d release=%.40s release_secs=%.2f wake_at_number=%d thread_r=%d thread_revents=%d "
               "thread_fd=%d thread_secs=%.1f closed_after=%d\n", fz ? "freeze" : "nofreeze", froze == 0 || !fz, r, dt,
               wake, evp_r, evp_revents, evp_fd, evp_secs, fcntl(e, F_GETFD) < 0);
        return 0;
    }
    if (!strcmp(c, "evcancel")) {
        /* 100 times: libcuda's thread waits in ppoll on its import event
         * (a new client each time) and is cancelled there and joined; then
         * quiesce, release, resume. Every use ends with its thread: no
         * slot stays pinned, and a new import gets an event at the end
         * (external review of 118d552af: cancellation leaked a slot). */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup_as(dir, 1)) return 3;
        start_ctl();
        static volatile int cn_stage;
        static uint32_t cn_h;
        void *waiter(void *arg) {
            (void)arg;
            struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
            struct rm_alloc a = { .hRoot = cn_h, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
            ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
            cn_stage = 1;
            struct pollfd q = { -1, POLLIN, 0 };
            struct timespec ts = { 10, 0 };
            ppoll(&q, 1, &ts, NULL);
            cn_stage = 2;
            return NULL;
        }
        int bad = 0;
        char q[256], r[256], r3[256];
        for (int i = 0; i < 100; i++) {
            cn_stage = 0, cn_h = 1000 + (uint32_t)i;
            pthread_t t;
            pthread_create(&t, NULL, waiter, NULL);
            for (int k = 0; cn_stage < 1 && k < 5000; k++) usleep(1000);
            usleep(20000);  /* in ppoll */
            pthread_cancel(t);
            pthread_join(t, NULL);
            ctl("quiesce", q, sizeof(q));
            ctl("release", r, sizeof(r));
            if (strncmp(r, "ok released", 11)) bad++;
            ctl("resume", r3, sizeof(r3));
        }
        int pinned = 0;
        for (int i = 0; i < 16; i++) pinned += evs[i].gen && __atomic_load_n(&evs[i].fd, __ATOMIC_SEQ_CST) >= 0;
        struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
        struct rm_alloc a = { .hRoot = 5000, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
        ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
        printf("cycles=100 release_failed=%d slots_pinned=%d last_import_status=%u last_event=%d\n", bad, pinned, a.status,
               (int)(long long)fp.pOsEvent);
        return 0;
    }
    if (!strcmp(c, "qbusy")) {
        /* argv[2] env, argv[3] imp|exp, argv[4] n, argv[5] hold-sender
         * 0/1, argv[6] app fds: a handoff, then at once hold + quiesce, as
         * the tool may. The tool retries only a reply starting "err busy"
         * (ctl_rep_ms); any other err fails the suspend (review of
         * 118d552af, G2). */
        const char *env = argc > 2 ? argv[2] : "none";
        int exp = argc > 3 && !strcmp(argv[3], "exp"), n = argc > 4 ? atoi(argv[4]) : 100,
            hold = argc > 5 && atoi(argv[5]), fill = argc > 6 ? atoi(argv[6]) : 0;
        if (deny_env(env)) return 3;
        if (fill) {
            struct rlimit rl = { (rlim_t)fill + 1024, (rlim_t)fill + 1024 };
            if (setrlimit(RLIMIT_NOFILE, &rl)) return 5;
            int z = open("/dev/null", O_RDONLY);
            for (int i = 0; i < fill; i++) if (dup(z) < 0) return 6;
        }
        start_ctl();
        settled_count();
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                   .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        int ok = 0, retryable = 0, fails = 0;
        double worst = 0;
        char first_fail[200] = "";
        for (int i = 0; i < n; i++) {
            if (hold) __atomic_store_n(&ksend_hold, 1, __ATOMIC_SEQ_CST);
            CUmemGenericAllocationHandle h = 0;
            if (exp) {
                int fd = -1;
                if (w_mem_create(&h, 2 << 20, &pr, 0) || w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 3;
                close(fd);
            } else if (imp_one(&h)) return 3;
            w_release(h);
            ctl("hold", rep, sizeof(rep));
            double t0 = now_s();
            ctl("quiesce", rep, sizeof(rep));
            double dt = now_s() - t0;
            if (dt > worst) worst = dt;
            if (!strncmp(rep, "ok", 2)) ok++;
            else if (!strncmp(rep, "err busy", 8)) retryable++;
            else if (!fails++) snprintf(first_fail, sizeof(first_fail), "%s", rep);
            __atomic_store_n(&ksend_hold, 0, __ATOMIC_SEQ_CST);
            ctl("resume", rep, sizeof(rep));
        }
        sp(first_fail);
        printf("env=%s what=%s n=%d app_fds=%d ok=%d tool_retries=%d tool_fails=%d worst_quiesce_secs=%.3f first_fail=%.120s\n",
               env, exp ? "exp" : "imp", n, fill, ok, retryable, fails, worst, first_fail[0] ? first_fail : "none");
        return 0;
    }
    if (!strcmp(c, "atforkorder")) {
        /* argv[2] before|after: the app's atfork child handler runs
         * before or after the shim's. The shim's numbers (control socket,
         * lease pidfd, an import event) hold the app's pipes once the
         * app's handler ran; each must be the app's pipe when fork returns
         * in the child, and still work in the program it execs. */
        int which = argc > 2 && !strcmp(argv[2], "after") ? 2 : 1;
        if (which == 2) pthread_atfork(NULL, NULL, afo_after);
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
        struct rm_alloc a = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
        ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
        afo_num[0] = listen_fd, afo_num[1] = lease_fd, afo_num[2] = (int)(long long)fp.pOsEvent, afo_n = 3;
        for (int i = 0; i < afo_n; i++) if (afo_num[i] < 3 || afo_num[i] >= 800) { printf("nums=bad\n"); return 3; }
        int res[2];
        if (pipe(res) || dup2(res[1], 900) < 0) return 3;
        close(res[1]);
        settled_count();
        afo_arm = which;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            int kept = 0;
            for (int i = 0; i < afo_n; i++) {
                struct stat st;
                kept += fstat(afo_num[i], &st) == 0 && st.st_ino == afo_ino[i] && afo_ino[i];
            }
            char o[128], cmd[160];
            snprintf(o, sizeof(o), "child_pipes_kept=%d/%d", kept, afo_n);
            (void)!write(900, o, strlen(o) + 1);
            close(900);
            snprintf(cmd, sizeof(cmd), "echo x >&%d && echo x >&%d && echo x >&%d", afo_num[0], afo_num[1], afo_num[2]);
            execl("/bin/sh", "sh", "-c", cmd, (char *)NULL);
            _exit(127);
        }
        afo_arm = 0;
        close(900);
        char o[128] = "";
        int st = 0;
        if (child_line(k, res[0], o, sizeof(o), 30, &st) < 0) { printf("child=hung\n"); ctl("resume", rep, sizeof(rep)); return 0; }
        ctl("resume", rep, sizeof(rep));
        printf("order=%s nums=%d,%d,%d %s exec_status=%d\n", which == 1 ? "before" : "after", afo_num[0], afo_num[1],
               afo_num[2], o, WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st));
        return 0;
    }
    if (!strcmp(c, "afoalias")) {
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
        struct rm_alloc a = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
        ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
        int e = (int)(long long)fp.pOsEvent, res[2];
        if (e < 3 || e == ev_libcuda_fd || pipe(afo_ready) || pipe(res)) return 3;
        settled_count();
        afo_num[0] = e;
        afo_arm = 4;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            /* Shared file position also proves identity with kcmp denied.
             * ev_setup uses a regular file as the fake device. */
            int kept = lseek(ev_libcuda_fd, 42, SEEK_SET) == 42 && lseek(e, 0, SEEK_CUR) == 42;
            char o[80];
            snprintf(o, sizeof(o), "parent_match=%d child_kept_alias=%d", afo_match, kept);
            (void)!write(res[1], o, strlen(o) + 1);
            _exit(0);
        }
        afo_arm = 0;
        close(res[1]);
        retire_all();
        if (fcntl(e, F_GETFD) >= 0 || errno != EBADF || dup2(ev_libcuda_fd, e) != e ||
            write(afo_ready[1], "x", 1) != 1) return 3;
        char o[80] = "";
        int st = 0;
        if (child_line(k, res[0], o, sizeof(o), 10, &st) < 0 || st != 0) return 3;
        printf("%s\n", o);
        return 0;
    }
    if (!strcmp(c, "afoopen")) {
        /* The app's atfork child handler, run before the shim's, opens
         * the lease holder's pidfd at the lease's number, the GPU device
         * file at an import event's and an eventfd with the wake's count at
         * the wake's (afo_reopen). Each must still
         * be the app's open when fork returns in the child. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        struct rm_fabric_import fp = { .pOsEvent = (uint64_t)-1 };
        struct rm_alloc a = { .hRoot = 7, .hClass = NV00F9_MEMORY_FABRIC_IMPORT_V2, .pAllocParms = (uint64_t)(uintptr_t)&fp };
        ioctl(ev_libcuda_fd, NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc), &a);
        afo_num[0] = lease_fd, afo_num[1] = (int)(long long)fp.pOsEvent, afo_num[2] = ev_wake_fd, afo_n = 3;
        for (int i = 0; i < afo_n; i++) if (afo_num[i] < 3 || afo_num[i] >= 800) { printf("nums=bad\n"); return 3; }
        afo_lpid = lease_pid;
        int res[2];
        if (pipe(res)) return 3;
        settled_count();
        afo_arm = 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            close(res[0]);
            int kept = 0;
            for (int i = 0; i < afo_n; i++)
                kept += fcntl(800 + i, F_GETFD) >= 0 && syscall(SYS_kcmp, getpid(), getpid(), 0 /* KCMP_FILE */, afo_num[i], 800 + i) == 0;
            char o[128];
            snprintf(o, sizeof(o), "child_app_files_kept=%d/%d", kept, afo_n);
            (void)!write(res[1], o, strlen(o) + 1);
            _exit(0);
        }
        afo_arm = 0;
        close(res[1]);
        char o[128] = "";
        int st = 0;
        if (child_line(k, res[0], o, sizeof(o), 30, &st) < 0) { printf("child=hung\n"); ctl("resume", rep, sizeof(rep)); return 0; }
        ctl("resume", rep, sizeof(rep));
        printf("lease_pid=%s %s\n", afo_lpid > 0 ? "set" : "unset", o);
        return 0;
    }
    if (!strcmp(c, "forkq")) {
        /* argv[2] fork|rawfork: the child's first call into the shim is an
         * import (no lock of the shim's taken before), released, then two rounds of
         * hold, quiesce and resume. Each quiesce must find the memory
         * gate empty. */
        int raw = argc > 2 && !strcmp(argv[2], "rawfork");
        int res[2];
        if (pipe(res)) return 3;
        extern pid_t _Fork(void);
        pid_t k = raw ? _Fork() : fork();
        if (k < 0) return 3;
        if (!k) {
            close(res[0]);
            CUmemGenericAllocationHandle hi = 0;
            int ir = imp_one(&hi);
            if (!ir) ir = (int)w_release(hi);  /* (an import with no known exporter refuses quiesce) */
            start_ctl();
            char q[2][160], o[400];
            for (int i = 0; i < 2; i++) {
                char a[160] = "", b[160] = "";
                ctl("hold", a, sizeof(a));
                q[i][0] = 0;
                ctl("quiesce", q[i], sizeof(q[i]));
                ctl("resume", b, sizeof(b));
                sp(q[i]);
            }
            snprintf(o, sizeof(o), "import=%d quiesce1=%.40s quiesce2=%.40s inflight=%d", ir, q[0], q[1], mgate.inflight);
            (void)!write(res[1], o, strlen(o) + 1);
            _exit(0);
        }
        close(res[1]);
        char o[400] = "";
        int st = 0;
        if (child_line(k, res[0], o, sizeof(o), 60, &st) < 0) { printf("child=hung\n"); return 0; }
        printf("child=done %s\n", o);
        return 0;
    }
    if (!strcmp(c, "forklock") || !strcmp(c, "forkucx")) {
        int ucx = !strcmp(c, "forkucx");
        const char *mode = argc > 4 ? argv[4] : "";
        if (!strcmp(mode, "live")) {
            fork_ctx();
            ux_outstanding = 1;
        }
        if (!strcmp(mode, "early")) afo_arm = 5;
        if (!strcmp(mode, "device")) ucx_dev_live = 1;
        if (!strcmp(mode, "active")) ux_enter(1);
        if (!strcmp(mode, "close") || !strcmp(mode, "threads")) {
            ux_released = 1;  /* inside worker_destroy */
            int pair[2];
            if (pipe(pair)) return 3;
            app_fd = ux_keep_fd = pair[0];
            ux_keep_with = pair[1];
        }
        /* argv[2] a lock of the shim's, argv[3] fork|rawfork: another
         * thread holds the lock across the fork, before the first import
         * (the keeper has not started). The child must import, export and
         * answer its control plane without waiting for the lock. */
        pthread_mutex_t *m = argc > 2 ? lock_named(argv[2]) : NULL;
        int raw = argc > 3 && !strcmp(argv[3], "rawfork");
        if (!m) return 3;
        pthread_t t;
        pthread_create(&t, NULL, !strcmp(mode, "config") ? fork_config : fl_holder, m);
        for (int i = 0; !__atomic_load_n(&fl_held, __ATOMIC_ACQUIRE) && i < 5000; i++) usleep(1000);
        if (!__atomic_load_n(&fl_held, __ATOMIC_ACQUIRE)) return 3;
        int res[2];
        if (pipe(res)) return 3;
        extern pid_t _Fork(void);
        pid_t k = raw ? _Fork() : fork();
        if (k < 0) return 3;
        if (!k) {
            syscall(SYS_close, res[0]);
            char o[400];
            if (ucx) fork_ucx(o, sizeof(o), m, mode);
            else child_work(o, sizeof(o));
            (void)!write(res[1], o, strlen(o) + 1);
            _exit(0);
        }
        close(res[1]);
        char o[400] = "";
        int st = 0, hung = child_line(k, res[0], o, sizeof(o), 20, &st) < 0;
        __atomic_store_n(&fl_done, 1, __ATOMIC_RELEASE);
        pthread_join(t, NULL);
        if (!strcmp(mode, "live") && (ux_n_objs != 1 || ux_outstanding != 1 || ux_destroyed)) return 3;
        if (app_fd && fcntl(app_fd, F_GETFD) < 0) return 3;
        printf("lock=%s how=%s child=%s %s\n", argv[2], raw ? "rawfork" : "fork", hung ? "hung" : "done", o);
        return 0;
    }
    if (!strcmp(c, "rawfork4")) {
        /* A _Fork child (no atfork handler) whose 4 threads enter the shim
         * at once, while a parent thread held kmu at the _Fork: one resets
         * the child's state, the others wait for it, none blocks. */
        pthread_t t;
        pthread_create(&t, NULL, fl_holder, &kmu);
        for (int i = 0; !fl_held && i < 5000; i++) usleep(1000);
        int res[2];
        if (pipe(res)) return 3;
        extern pid_t _Fork(void);
        pid_t k = _Fork();
        if (k < 0) return 3;
        if (!k) {
            close(res[0]);
            static volatile int go;
            static int ok[4];
            void *w4(void *a) {
                long i = (long)a;
                while (!go) {}
                CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                           .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } };
                CUmemGenericAllocationHandle h = 0, hi = 0;
                int fd = -1;
                ok[i] = !imp_one(&hi) && !w_mem_create(&h, 2 << 20, &pr, 0) &&
                        !w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0);
                return NULL;
            }
            pthread_t w[4];
            for (long i = 0; i < 4; i++) pthread_create(&w[i], NULL, w4, (void *)i);
            go = 1;
            for (int i = 0; i < 4; i++) pthread_join(w[i], NULL);
            char o[128];
            snprintf(o, sizeof(o), "threads_ok=%d", ok[0] + ok[1] + ok[2] + ok[3]);
            (void)!write(res[1], o, strlen(o) + 1);
            _exit(0);
        }
        close(res[1]);
        char o[128] = "";
        int st = 0, hung = child_line(k, res[0], o, sizeof(o), 20, &st) < 0;
        fl_done = 1;
        pthread_join(t, NULL);
        printf("child=%s %s\n", hung ? "hung" : "done", o);
        return 0;
    }
    if (!strcmp(c, "evfork")) {
        /* Check the child's state while it still holds the inherited
         * event and wake, then exec and check that neither leaked. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        pthread_t t;
        pthread_create(&t, NULL, ev_thread, NULL);
        ev_wait_stage(1);
        int e = ev_num, w = ev_wake_fd, res[2];
        if (e < 3 || w < 3 || pipe2(res, O_CLOEXEC)) return 3;
        pid_t k = fork();
        if (k < 0) return 3;
        if (!k) {
            int reset = ev_wake_fd == -1;
            for (int i = 0; i < (int)(sizeof(evs) / sizeof(evs[0])); i++)
                reset &= evs[i].fd == -1 && !evs[i].gen;
            int cloexec = fcntl(e, F_GETFD) == FD_CLOEXEC && fcntl(w, F_GETFD) == FD_CLOEXEC;
            char o[160];
            snprintf(o, sizeof(o), "child_reset=%d child_cloexec=%d", reset, cloexec);
            (void)!write(res[1], o, strlen(o) + 1);
            snprintf(o, sizeof(o), "[ ! -L /proc/self/fd/%d ] && [ ! -L /proc/self/fd/%d ]", e, w);
            execl("/bin/sh", "sh", "-c", o, (char *)NULL);
            _exit(127);
        }
        char o[160] = "";
        int st = 0;
        close(res[1]);
        if (child_line(k, res[0], o, sizeof(o), 10, &st) < 0 || st != 0) return 3;
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        ev_wait_stage(3);
        pthread_join(t, NULL);
        printf("event=%d parent_open=%d %s\n", e, fcntl(e, F_GETFD) >= 0, o);
        return 0;
    }
    if (!strcmp(c, "armvoid")) {
        /* argv[2] env, argv[3] mode, argv[4] app fds. As the tool: hold,
         * quiesce, "void 0", release; then an app thread imports a POSIX
         * fd, and the tool freezes the app and sends the armed "void".
         * Mode 1: the import's handoff sender (pidfd_getfd denied) is held
         * in its close (the hook) at the freeze; mode 2: no hook, the
         * freeze is taken the moment a sender is counted. Then resume. */
        const char *env = argc > 2 ? argv[2] : "nogetfd";
        int mode = argc > 3 ? atoi(argv[3]) : 1, fill = argc > 4 ? atoi(argv[4]) : 0;
        int rdma = argc > 5 && !strcmp(argv[5], "rdma");  /* a verbs file, not an import */
        if (deny_env(env)) return 3;
        if (fill) {
            struct rlimit rl = { (rlim_t)fill + 1024, (rlim_t)fill + 1024 };
            if (setrlimit(RLIMIT_NOFILE, &rl)) return 5;
            int z = open("/dev/null", O_RDONLY);
            for (int i = 0; i < fill; i++) if (dup(z) < 0) return 6;
        }
        start_ctl();
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR,
                                   .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = 0 } };
        CUmemGenericAllocationHandle h = 0;
        int fd = -1;
        if (w_mem_create(&h, 2 << 20, &pr, 0) || w_export(&fd, h, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0)) return 3;
        for (int k = 0; k < 3000 && __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST); k++) usleep(1000);
        char all[1500] = "";
        const char *seq[] = { "hold", "quiesce", "void 0", "release" };
        for (int i = 0; i < 4; i++) {
            rep[0] = 0;
            ctl(seq[i], rep, sizeof(rep));
            size_t k = strlen(all);
            snprintf(all + k, sizeof(all) - k, "%s%s=%.50s", k ? "|" : "", seq[i], rep);
        }
        if (mode == 1) __atomic_store_n(&ksend_hold, 1, __ATOMIC_SEQ_CST);
        pthread_t t;
        pthread_create(&t, NULL, rdma ? av_rdma : av_import, NULL);
        /* Until the import has a sender, is done, or waits at the gate (3 s at most). */
        for (double t0 = now_s(); now_s() - t0 < 3.0;) {
            if (av_done || __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST) || __atomic_load_n(&mgate.waiting, __ATOMIC_SEQ_CST)) break;
            if (mode != 2) usleep(1000);
        }
        if (mode == 1) for (int i = 0; i < 300 && !av_done && !__atomic_load_n(&mgate.waiting, __ATOMIC_SEQ_CST); i++) usleep(1000);
        int ns = __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST), gw = __atomic_load_n(&mgate.waiting, __ATOMIC_SEQ_CST);
        double t0 = now_s();
        char vr[GPUSHARE_REPLY_MAX] = "";
        frozen_request("void", vr, sizeof(vr));
        double vs = now_s() - t0;
        __atomic_store_n(&ksend_hold, 0, __ATOMIC_SEQ_CST);
        char rr[GPUSHARE_REPLY_MAX] = "", q2[GPUSHARE_REPLY_MAX] = "";
        ctl("resume", rr, sizeof(rr));
        pthread_join(t, NULL);
        /* The next capture: a verbs file opened with the gates closed is
         * unkept, and refused while it lives. */
        if (rdma) {
            ctl("hold", q2, sizeof(q2));
            ctl("quiesce", q2, sizeof(q2));
            char r3[GPUSHARE_REPLY_MAX];
            ctl("resume", r3, sizeof(r3));
        }
        sp(all), sp(vr), sp(rr), sp(q2);
        printf("env=%s mode=%d steps=%s senders_at_freeze=%d waiting_at_gate=%d armed_void=%.140s void_secs=%.2f "
               "resume=%.60s late_import=%d next_quiesce=%.200s\n", env, mode, all, ns, gw, vr, vs, rr, av_r,
               q2[0] ? q2 : "none");
        return 0;
    }
    if (!strcmp(c, "postqimp")) {
        /* argv[2] env: hold, quiesce, "void 0"; then an app thread imports
         * a POSIX fd no shim on this node exported; then release, as the
         * tool sends it (the review of 71f3f4df9, J1). The import must not
         * reach the driver unrecorded: either it waits before libcuda's
         * call, or release refuses it (no known exporter). */
        const char *env = argc > 2 ? argv[2] : "none";
        if (deny_env(env)) return 3;
        start_ctl();
        pq_orig = REAL(r_import, "cuMemImportFromShareableHandle");
        r_import = pq_count;
        char all[1200] = "";
        const char *seq[] = { "hold", "quiesce", "void 0" };
        for (int i = 0; i < 3; i++) {
            rep[0] = 0;
            ctl(seq[i], rep, sizeof(rep));
            size_t k = strlen(all);
            snprintf(all + k, sizeof(all) - k, "%s%s=%.40s", k ? "|" : "", seq[i], rep);
        }
        pthread_t t;
        pthread_create(&t, NULL, av_import, NULL);
        usleep(300000);
        int calls = __atomic_load_n(&pq_calls, __ATOMIC_SEQ_CST), recorded;
        slock(&mu);
        recorded = n_imps;
        pthread_mutex_unlock(&mu);
        char rr[GPUSHARE_REPLY_MAX] = "";
        ctl("release", rr, sizeof(rr));
        int done_at_release = av_done;
        ctl("resume", rep, sizeof(rep));
        pthread_join(t, NULL);
        sp(all), sp(rr);
        printf("env=%s steps=%s driver_import_before_release=%d import_returned_before_release=%d "
               "imps_recorded_at_release=%d release=%.160s late_import=%d driver_imports=%d\n", env, all, calls,
               done_at_release, recorded, rr, av_r, pq_calls);
        return 0;
    }
    if (!strcmp(c, "postqrdma")) {
        /* argv[2] env: hold, quiesce, "void 0"; then NCCL opens its first
         * verbs device (no fence: none was open at quiesce); then release.
         * Refused, naming the file; after resume, every quiesce refuses
         * while it lives; once NCCL closes it, quiesce answers ok. */
        const char *env = argc > 2 ? argv[2] : "none";
        if (deny_env(env)) return 3;
        start_ctl();
        const char *seq[] = { "hold", "quiesce", "void 0" };
        for (int i = 0; i < 3; i++) ctl(seq[i], rep, sizeof(rep));
        pthread_t t;
        pthread_create(&t, NULL, av_rdma, NULL);
        pthread_join(t, NULL);
        char rr[GPUSHARE_REPLY_MAX] = "", q2[GPUSHARE_REPLY_MAX] = "", q3[GPUSHARE_REPLY_MAX] = "";
        int senders = __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST);
        ctl("release", rr, sizeof(rr));
        char vr[GPUSHARE_REPLY_MAX] = "";
        ctl("void 0", vr, sizeof(vr));  /* the rollback's, nothing released (the tool's void_all) */
        ctl("resume", rep, sizeof(rep));
        ctl("hold", rep, sizeof(rep));
        ctl("quiesce", q2, sizeof(q2));
        ctl("resume", rep, sizeof(rep));
        nvsnap_gpushare_rdma_fd(av_rdma_fd, 0);  /* NCCL closes the device */
        close(av_rdma_fd);
        ctl("hold", rep, sizeof(rep));
        ctl("quiesce", q3, sizeof(q3));
        ctl("resume", rep, sizeof(rep));
        sp(rr), sp(q2), sp(q3), sp(vr);
        printf("env=%s senders=%d release=%.200s rollback_void=%.200s quiesce_while_open=%.200s quiesce_after_close=%.60s\n",
               env, senders, rr, vr, q2, q3);
        return 0;
    }
    if (!strcmp(c, "ctlemfile")) {
        /* External review 2026-12-14 (P1): after "hold", the app's table
         * fills (a restored import's wake eventfd and device file took the
         * last numbers). "resume" comes: the control thread's accept fails
         * with EMFILE. Once numbers are free again, "resume" must still be
         * served (the thread must not have exited), and the launches run. */
        start_ctl();
        settled_count();
        if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        struct rlimit rl = { 256, 256 };
        if (setrlimit(RLIMIT_NOFILE, &rl)) return 5;
        static int fill[256];
        int nf = 0;
        while (nf < 256 && (fill[nf] = open("/dev/null", O_RDONLY | O_CLOEXEC)) >= 0) nf++;
        if (nf < 2) return 6;
        close(fill[--nf]);  /* one free: the request's own socket takes it */
        pthread_t t;
        pthread_create(&t, NULL, ce_req, "resume");
        usleep(500000);
        int held_while_full = __atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST);
        for (int i = 0; i < 8 && nf > 0; i++) close(fill[--nf]);
        pthread_join(t, NULL);
        while (nf > 0) close(fill[--nf]);
        char r2[GPUSHARE_REPLY_MAX] = "";
        int rc2 = ctl("hold", r2, sizeof(r2));
        ctl("resume", rep, sizeof(rep));
        sp(ce_rep), sp(r2);
        printf("held_while_full=%d resume_rc=%d resume=%.80s resume_secs=%.2f launches_open=%d next_rc=%d next=%.40s\n",
               held_while_full, ce_rc, ce_rep, ce_secs, !__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST), rc2, r2);
        return 0;
    }
    if (!strcmp(c, "imexfull")) {
        /* After "hold", two
         * numbers are left; the first restored IMEX import takes both (its
         * wake eventfd and its device file), so a request arriving then
         * finds accept failing with EMFILE. argv[2] "resume": another
         * process sends "resume" while the table is full; "holderdeath":
         * the hold comes from another process, which dies while the table
         * is full, and another request ("void 0") arrives meanwhile. Then
         * the numbers are freed: the request is answered, the launches
         * run, and later requests are answered. */
        int death = argc > 2 && !strcmp(argv[2], "holderdeath");
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        settled_count();
        pid_t me = getpid(), holder = -1;
        int hp[2] = { -1, -1 };
        if (death) {  /* the holder: "hold", then it waits to be told to die */
            if (pipe(hp)) return 3;
            holder = fork();
            if (holder < 0) return 3;
            if (!holder) {
                close(hp[1]);
                char r[256] = "";
                request(me, "hold", -1, r, sizeof(r), NULL);
                char b;
                (void)!read(hp[0], &b, 1);
                _exit(strncmp(r, "ok held", 7) ? 1 : 0);
            }
            close(hp[0]);
            for (int i = 0; i < 5000 && !__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST); i++) usleep(1000);
        } else if (ctl("hold", rep, sizeof(rep)) || strcmp(rep, "ok held")) { printf("hold=%s\n", rep); return 3; }
        int held = __atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST);
        int cp[2];  /* the requesting process's answer */
        if (pipe2(cp, 0)) return 3;
        struct rlimit rl = { 256, 256 };
        if (setrlimit(RLIMIT_NOFILE, &rl)) return 5;
        static int fill[256];
        int nf = 0;
        while (nf < 256 && (fill[nf] = open("/dev/null", O_RDONLY | O_CLOEXEC)) >= 0) nf++;
        if (nf < 2) return 6;
        close(fill[--nf]), close(fill[--nf]);  /* two left */
        __atomic_store_n(&ev_stage, 0, __ATOMIC_SEQ_CST);
        pthread_t t;
        if (pthread_create(&t, NULL, ev_thread, NULL)) return 3;
        ev_wait_stage(1);
        int full = open("/dev/null", O_RDONLY | O_CLOEXEC) < 0 && errno == EMFILE;
        /* The other process's request, sent while the table is full. */
        pid_t cl = fork();
        if (cl < 0) return 3;
        if (!cl) {
            for (int i = 0; i < 16 && nf > 0; i++) close(fill[--nf]);  /* this child's copies: room for its socket */
            char r[GPUSHARE_REPLY_MAX] = "";
            double t0 = now_s();
            int rc = request(me, death ? "void 0" : "resume", -1, r, sizeof(r), NULL);
            char o[GPUSHARE_REPLY_MAX + 64];
            sp(r);
            snprintf(o, sizeof(o), "req_rc=%d req=%.60s req_secs=%.2f", rc, r[0] ? r : "none", now_s() - t0);
            (void)!write(cp[1], o, strlen(o) + 1);
            _exit(0);
        }
        usleep(500000);  /* cp[1] stays open here: closing it would free a number */
        int still_full = open("/dev/null", O_RDONLY | O_CLOEXEC) < 0 && errno == EMFILE;
        int hs = -1;
        if (death) {
            close(hp[1]);  /* the holder exits */
            waitpid(holder, &hs, 0);
            usleep(300000);
        }
        for (int i = 0; i < 8 && nf > 0; i++) close(fill[--nf]);
        close(cp[1]);
        char o[GPUSHARE_REPLY_MAX + 64] = "";
        int st = 0;
        if (child_line(cl, cp[0], o, sizeof(o), 40, &st) < 0) snprintf(o, sizeof(o), "req=hung");
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        pthread_join(t, NULL);
        while (nf > 0) close(fill[--nf]);
        int open_wait = 0;
        for (; open_wait < 5000 && __atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST); open_wait++) usleep(1000);
        int reopened = !__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST);
        char r2[GPUSHARE_REPLY_MAX] = "", r3[GPUSHARE_REPLY_MAX] = "";
        int rc2 = ctl("hold", r2, sizeof(r2));
        ctl("resume", r3, sizeof(r3));
        sp(r2), sp(r3);
        printf("held=%d full=%d still_full=%d ev_import=%d holder_status=%d %s launches_open=%d next_rc=%d next=%.30s "
               "next_resume=%.30s\n", held, full, still_full, ev_import_status, death ? (WIFEXITED(hs) ? WEXITSTATUS(hs) : 99) : 0,
               o, reopened, rc2, r2, r3);
        return 0;
    }
    if (!strcmp(c, "forkgrow")) {
        /* A moving realloc has retired the old vector. RESERVE has not
         * stored the new address yet. Make any access to the old one
         * fault deterministically, independent of allocator placement. */
        size_t len = sysconf(_SC_PAGESIZE);
        void *old = mmap(NULL, len, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (old == MAP_FAILED || argc != 4) return 3;
        if (!strcmp(argv[2], "imports")) imps = old, n_imps = cap_imps = 1;
        else if (!strcmp(argv[2], "exports")) exps = old, n_exps = cap_exps = 1;
        else if (!strcmp(argv[2], "multicast")) mcs = old, n_mcs = cap_mcs = 1;
        else return 3;
        /* An empty vector can still have a stale capacity and pointer. */
        krefs = old, cap_krefs = 1;
        struct rlimit none = { 0, 0 };
        if (setrlimit(RLIMIT_CORE, &none)) return 3;
        extern pid_t _Fork(void);
        pid_t k = !strcmp(argv[3], "rawfork") ? _Fork() : fork();
        if (k < 0) return 3;
        if (!k) {
            shim_image();
            if (imps || n_imps || cap_imps || exps || n_exps || cap_exps || mcs || n_mcs || cap_mcs ||
                krefs || n_krefs || cap_krefs) _exit(4);
            _exit(0);
        }
        int status;
        if (waitpid(k, &status, 0) != k || krefs != old || n_imps + n_exps + n_mcs != 1) return 3;
        printf("status=%d signal=%d\n", status, WIFSIGNALED(status) ? WTERMSIG(status) : 0);
        return 0;
    }
    if (!strcmp(c, "evretry")) {
        /* An import event at a
         * number above the fd limit (134, limit lowered to 96) is in use
         * when "release" comes: the wake cannot be put there (dup3:
         * EBADF), so release fails. The limit is restored and the tool
         * rolls back. The next release, with the use still held,
         * must retire the event then (the wake at its number), not take it
         * as retired already with the GPU device file left open there. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        settled_count();
        /* The app keeps a retain, so release leaves the mapping in place.
         * Only the successful retry may mark it for the checkpoint. */
        extern int stub_map_ok, stub_allocs;
        stub_map_ok = 1;
        CUmemAllocationProp pr = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                                   .location = { CU_MEM_LOCATION_TYPE_DEVICE, 0 } };
        CUmemGenericAllocationHandle h, retained;
        if (w_mem_create(&h, 2 << 20, &pr, 0) || w_map(0x10000000, 2 << 20, 0, h, 0) ||
            w_retain(&retained, (void *)0x10000000) || n_lmaps != 1) return 3;
        static int pad[200];
        int np = 0;
        do {
            int f = open("/dev/null", O_RDONLY | O_CLOEXEC);
            if (f < 0) return 5;
            pad[np++] = f;
        } while (pad[np - 1] < 132);
        __atomic_store_n(&ev_stage, 0, __ATOMIC_SEQ_CST);
        ev_in = 0;
        pthread_t t;
        if (pthread_create(&t, NULL, ev_thread, NULL)) return 3;
        ev_wait_stage(1);
        int e = ev_num;
        while (np > 0) close(pad[--np]);
        ev_hold = 1;
        __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
        for (int k = 0; !ev_in && k < 5000; k++) usleep(100);
        struct rlimit old, low;
        if (!ev_in || getrlimit(RLIMIT_NOFILE, &old)) return 5;
        low = old, low.rlim_cur = 96;
        char q1[256] = "", r1[256] = "", res[256] = "", q2[256] = "", r2[256] = "";
        ctl("quiesce", q1, sizeof(q1));
        if (setrlimit(RLIMIT_NOFILE, &low)) return 5;
        ctl("release", r1, sizeof(r1));
        if (setrlimit(RLIMIT_NOFILE, &old)) return 5;
        char load[256] = "", remap[256] = "";
        printf("ckpt1=%d\n", lmaps[0].ckpt);
        ctl("load", load, sizeof(load));
        ctl("remap", remap, sizeof(remap));
        sp(load), sp(remap);
        printf("load=%s remap=%s allocs=%d\n", load, remap, stub_allocs);
        ctl("resume", res, sizeof(res));
        ctl("quiesce", q2, sizeof(q2));
        ctl("release", r2, sizeof(r2));
        printf("ckpt2=%d\n", lmaps[0].ckpt);
        int dev_at_e = link_is(e, ev_dev), wake_at_e = link_is(e, "anon_inode:[eventfd]");
        ev_hold = 0;
        ev_wait_stage(3);
        pthread_join(t, NULL);
        char r3[256] = "";
        ctl("resume", r3, sizeof(r3));
        sp(q1), sp(r1), sp(res), sp(q2), sp(r2);
        printf("event=%d release1=%.60s rollback=%.20s quiesce2=%.20s release2=%.40s device_at_event_after_release2=%d "
               "wake_at_event=%d dev_open_after_use=%d\n", e, r1, res, q2, r2, dev_at_e, wake_at_e, link_is(e, ev_dev));
        return 0;
    }
    if (!strcmp(c, "closerace")) {
        /* 1000 times: two shim threads release the same variable at once
         * (shim_fd_close twice), while an app thread puts its file at
         * the number as soon as it is free. The hooks force the
         * interleaving the swap must exclude: the first close waits, once
         * done, for the app's file to land; a second close of that number
         * waits for it too. The shim's file must be closed exactly once,
         * the app's never, and no fd left over. */
        int n0 = fdlist(NULL), shim_once = 0, app_closed = 0, app_kept = 0, reused = 0;
        char af[] = "/tmp/gsraceXXXXXX";
        int a = mkstemp(af);
        if (a < 0 || pwrite(a, "abc", 3, 0) != 3) return 3;
        unlink(af);
        struct stat as;
        fstat(a, &as);
        cr_app_ino = as.st_ino;
        for (int i = 0; i < 1000; i++) {
            int pp[2], rp[2];
            if (pipe2(pp, O_CLOEXEC) || pipe2(rp, O_CLOEXEC)) return 3;
            pid_t k = fork();
            if (k < 0) return 3;
            if (!k) {
                close(rp[0]);
                before_close = cr_before, after_close = cr_after;
                struct stat ss;
                fstat(pp[1], &ss);
                cr_shim_ino = ss.st_ino;
                cr_s = pp[1], cr_v = pp[1], cr_got = -1, cr_go = 0;
                cr_entered = cr_shim_closes = cr_app_closes = 0;
                cr_app = a;
                pthread_t t1, t2, t3;
                pthread_create(&t3, NULL, cr_app_thread, NULL);
                pthread_create(&t1, NULL, cr_closer, NULL);
                pthread_create(&t2, NULL, cr_closer, NULL);
                __atomic_store_n(&cr_go, 1, __ATOMIC_SEQ_CST);
                pthread_join(t1, NULL), pthread_join(t2, NULL), pthread_join(t3, NULL);
                before_close = NULL, after_close = NULL;
                int o[4] = { 0, cr_app_closes, 0, 0 };
                struct stat ws;  /* the write end, the shim's file: closed in this child */
                o[0] = cr_shim_closes == 1 && (fstat(pp[1], &ws) != 0 || ws.st_ino != cr_shim_ino);
                if (cr_got >= 0) {
                    struct stat gs;
                    char b[4] = "";
                    o[2] = 1;
                    o[3] = fstat(cr_got, &gs) == 0 && gs.st_ino == cr_app_ino && pread(cr_got, b, 3, 0) == 3 &&
                           !memcmp(b, "abc", 3);
                }
                (void)!write(rp[1], o, sizeof(o));
                _exit(0);
            }
            close(rp[1]);
            int o[4] = { 0, 1, 0, 0 };
            if (read(rp[0], o, sizeof(o)) != sizeof(o)) o[0] = 0, o[1] = 1;
            waitpid(k, NULL, 0);
            shim_once += o[0], app_closed += o[1], reused += o[2], app_kept += o[3];
            close(rp[0]), close(pp[0]), close(pp[1]);
        }
        before_close = NULL, after_close = NULL;
        close(a);
        printf("shim_closed_once=%d app_closes=%d app_reused=%d app_file_intact=%d before=%d after=%d\n", shim_once,
               app_closed, reused, app_kept, n0, fdlist(NULL));
        return 0;
    }
    if (!strcmp(c, "evdrain")) {
        /* 1000 release/import cycles, a use of the event held at each
         * release (the wake is put at its number), and the app reading
         * that number (draining the wake eventfd). Neither the app's
         * fd count nor a fork child's may grow per cycle. */
        char dir[] = "/tmp/gsevXXXXXX";
        if (ev_setup(dir)) return 3;
        start_ctl();
        int n0 = settled_count(), bad = 0, drained = 0, at_wake = 0, cmin = 1 << 30, cmax = -1, cfirst = -1, wake_open = -1;
        char q[256], r[256], r3[256];
        for (int i = 0; i < 1000; i++) {
            __atomic_store_n(&ev_stage, 0, __ATOMIC_SEQ_CST);
            ev_in = 0;
            pthread_t t;
            if (pthread_create(&t, NULL, ev_thread, NULL)) return 3;
            ev_wait_stage(1);
            int e = ev_num;
            ev_hold = 1;
            __atomic_store_n(&ev_stage, 2, __ATOMIC_SEQ_CST);
            for (int k = 0; !ev_in && k < 5000; k++) usleep(100);
            ctl("quiesce", q, sizeof(q));
            ctl("release", r, sizeof(r));
            if (strncmp(r, "ok released", 11) || !ev_in) bad++;
            unsigned long long v;
            at_wake += e >= 0 && syscall(SYS_kcmp, getpid(), getpid(), 0 /* KCMP_FILE */, e, ev_wake_fd) == 0;
            if (e >= 0 && read(e, &v, sizeof(v)) == sizeof(v)) drained++;  /* the wake, at the event's number */
            ev_hold = 0;
            ev_wait_stage(3);
            pthread_join(t, NULL);
            ctl("resume", r3, sizeof(r3));
            int res[2], w = ev_wake_fd;
            settled_count();  /* no short-lived fd of a shim thread's in the child */
            if (pipe(res)) return 3;
            pid_t k = fork();
            if (!k) {
                int o[2] = { fdlist(NULL) - 2, fcntl(w, F_GETFD) >= 0 };
                (void)!write(res[1], o, sizeof(o));
                _exit(0);
            }
            int o[2] = { -1, -1 };
            waitpid(k, NULL, 0);
            (void)!read(res[0], o, sizeof(o));
            close(res[0]), close(res[1]);
            if (cfirst < 0) cfirst = o[0];
            if (o[0] < cmin) cmin = o[0];
            if (o[0] > cmax) cmax = o[0];
            wake_open = o[1];
        }
        printf("cycles_failed=%d wake_at_number=%d wake_reads=%d child_fds_first=%d child_fds_min=%d child_fds_max=%d "
               "child_wake_left_open=%d before=%d after=%d\n", bad, at_wake, drained, cfirst, cmin, cmax, wake_open, n0,
               settled_count());
        return 0;
    }
    return 2;
}
'''


class ImportKeeper(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(F.CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = tempfile.mkdtemp()
        t = cls.tmp
        for name, text in (("stub.c", F.STUB), ("probe.c", PROBE)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c")],
                       check=True)
        subprocess.run(["gcc", "-O2", "-rdynamic", "-I", F.SRC, "-I", F.CUDA_INC, "-o", os.path.join(t, "probe"),
                        os.path.join(t, "probe.c"), os.path.join(t, "libcuda.so.1"), "-Wl,-rpath," + t, "-ldl",
                        "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, *args):
        p = subprocess.run([os.path.join(self.tmp, "probe")] + list(args), capture_output=True, text=True,
                           timeout=300)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        out = dict(kv.split("=", 1) for kv in p.stdout.split() if "=" in kv)
        out["stderr"] = p.stderr
        return out

    def check_cycles(self, *args):
        out = self.probe(*args)
        self.assertEqual(out["failed_at"], "0", out)
        self.assertEqual(out["pipe2"], "1", "the app's pipe2 failed after the cycles: %s" % out)
        self.assertEqual(out["after"], out["before"], "the shim left fds in the app's table: %s" % out)
        return out

    # Imports.

    # Every environment: unconfined, kcmp denied, pidfd_getfd denied (the
    # socket handoff), both denied (RuntimeDefault without CAP_SYS_PTRACE).
    ENVS = ("none", "nokcmp", "nogetfd", "rtd")

    def check_cycles_everywhere(self, case):
        outs = {}
        for env in self.ENVS:
            with self.subTest(env=env):
                outs[env] = self.check_cycles(case, env)
        return outs

    def test_1000_import_release_cycles_under_96_fds_leave_the_app_its_fds(self):
        self.check_cycles_everywhere("emfile")

    def check_count(self, *mode):
        out = self.probe("count", *mode)
        self.assertEqual((out["held_max"], out["held_min"]), (out["before"], out["before"]),
                         "an import changed the app's fd count: %s" % out)
        self.assertEqual(out["after"], out["before"], out)
        self.assertEqual(out["keeper_held"], "40", "the keeper did not hold each import's fd: %s" % out)
        self.assertEqual(out["urefs"], "0", out)

    def test_app_fd_count_unchanged_across_import_release_cycles(self):
        self.check_count()

    def test_app_fd_count_unchanged_across_import_release_cycles_kcmp_denied(self):
        self.check_count("nokcmp")

    def test_app_reusing_the_shims_numbers_around_an_imports_drop_keeps_its_files(self):
        out = self.probe("race")
        self.assertEqual(out["reused"], "0", "the shim held a number in the app's table for the import: %s" % out)
        self.assertEqual(out["app_files_lost"], "0", "the shim closed the app's file: %s" % out)
        self.assertNotEqual(out["hook_ran"], "0", "the drop hook never ran: %s" % out)

    def check_late(self, *mode):
        out = self.probe("late", "", *mode)
        self.assertEqual(out["child_status"], "0", out)
        self.assertEqual(out["first_peer"], "0", "the exporter was found at the import: %s" % out)
        self.assertEqual(out["held"], out["before"], "the import left an fd in the app's table: %s" % out)
        self.assertEqual((out["found"], out["key"]), ("1", "202"),
                         "the exporter that registered later was not found: %s" % out)
        self.assertEqual(out["after"], out["before"], out)
        self.assertEqual(out["urefs"], "0", "the keeper's reference stayed after the lookup found it: %s" % out)
        self.assertEqual(out["refusal"], "none", out)

    def test_late_exporter_found_through_the_keepers_copy(self):
        self.check_late()

    def test_late_exporter_found_through_the_keepers_copy_importer_kcmp_denied(self):
        self.check_late("nokcmp")

    def test_no_keeper_keeps_nothing_and_quiesce_refuses(self):
        out = self.probe("nokeeper")
        self.assertEqual(out["held"], out["before"], "an fd was kept in the app's table: %s" % out)
        self.assertEqual(out["urefs"], "0", out)
        self.assertTrue(out["refusal"].startswith("err_import_of_handle"), out)
        self.assertIn("no_known_exporter", out["refusal"], out)

    def test_the_keepers_reference_goes_with_the_import(self):
        out = self.probe("drop")
        self.assertEqual(out["held"], "1", out)
        self.assertEqual(out["after"], "0", out)

    # Exports, leases and forks: N cycles.

    def test_1000_export_cycles_under_96_fds(self):
        self.check_cycles_everywhere("expcycles")

    def test_1000_lease_cycles_under_96_fds(self):
        self.check_cycles_everywhere("leasecycles")

    def test_1000_fork_cycles_under_96_fds(self):
        for env, out in self.check_cycles_everywhere("forkcycles").items():
            self.assertEqual(out["inherited_closed"], "0", "a fork child closed a number it inherited (%s): %s" % (env, out))

    def test_1000_fork_exec_cycles_under_96_fds(self):
        for env, out in self.check_cycles_everywhere("forkexeccycles").items():
            self.assertEqual(out["exec_saw_extra_fds"], "0", "an exec'd child inherited a shim fd (%s): %s" % (env, out))

    def test_1000_quiesce_cycles_under_96_fds(self):
        for env, out in self.check_cycles_everywhere("quiescecycles").items():
            self.assertEqual((out["why"], out["kstate"]), ("none", "up"), "(%s): %s" % (env, out))

    # R1': the shim never touches a number the app owns.

    def test_shim_never_closes_dups_over_or_writes_an_app_owned_number(self):
        out = self.probe("appowned")
        self.assertEqual(out["child_status"], "0", "the fork child's shim touched an app-owned number: %s" % out)
        self.assertEqual(out["touched"], "0", "the shim's %s hit app-owned fd %s: %s" % (out["how"], out["touched_fd"], out))
        self.assertEqual(out["changed"], "0", "an app-owned fd is another file now: %s" % out)
        self.assertIn("release:ok_released", out["steps"], "the release step did not run: %s" % out)

    # Documented limit (R1'): an app that closes a number the shim owns.
    # These cases record what happens; they assert nothing.

    def test_limit_app_reuses_the_lease_pidfds_number(self):
        """Documents a limit, asserts nothing: an app that closes the lease
        pidfd's number (a number the shim owns) and reuses it can have its
        file closed when the lease ends. See docs/design/GPUSHARE.md, Known
        limits, "fd ownership (R1')"."""
        print("lease:", self.probe("leasereuse"))

    def test_limit_app_puts_a_listener_at_the_control_sockets_number(self):
        """Documents a limit, asserts nothing: an app that closes the control
        socket's number and puts its own listener there can have its
        connections accepted by the control thread. See
        docs/design/GPUSHARE.md, Known limits, "fd ownership (R1')"."""
        print("listener:", self.probe("listenreuse"))

    def test_limit_app_reuses_a_peer_request_sockets_number(self):
        """Documents a limit, asserts nothing: an app that closes a peer
        request socket's number while the peer is slow can have its file
        closed when the request ends. See docs/design/GPUSHARE.md, Known
        limits, "fd ownership (R1')"."""
        print("peer:", self.probe("peerreuse"))

    # A handoff that fails leaves only its object unkept (review of
    # 35c526d73, F2 and F3): "void 0" and "quiesce" refuse, naming it, while
    # it lives, and pass once it is released; the keeper stays up.

    def check_unkept(self, case, env, what, why, may_keep=False):
        """may_keep: another process's connection to the control socket,
        accepted and closed while the table is full, can free the slot
        the sender needs; the handoff then succeeds (kept=1) and the
        unarmed "void" answers "ok not released"."""
        out = self.probe(case, env, what)
        self.assertEqual(out["call"], "0", "the app's call failed: %s" % out)
        self.assertEqual((out["kstate"], out["kstate_after"], out["refused_all"]), ("up", "up", "0"),
                         "one object's failed handoff marked the whole process: %s" % out)
        if may_keep and out["kept"] == "1":
            self.assertEqual(out["void1"], "ok_not_released", out)
        else:
            for k in ("void1", "quiesce1"):
                self.assertTrue(out[k].startswith("err_unkept_%s_" % what),
                                "%s did not name the unkept %s: %s" % (k, what, out))
                self.assertIn(why, out[k], out)
        self.assertEqual(out["void2"], "ok_not_released", "the refusal outlived the %s: %s" % (what, out))
        self.assertEqual(out["quiesce2"], "ok_quiesced", "the refusal outlived the %s: %s" % (what, out))
        return out

    def test_a_full_fd_table_at_a_socket_handoff_leaves_only_that_object_unkept(self):
        for env in ("nogetfd", "rtd"):
            for what in ("import", "export"):
                with self.subTest(env=env, what=what):
                    self.check_unkept("fulltable", env, what, "Too_many_open_files", may_keep=True)
        # an export of a mapped allocation: its record has an id, and
        # stays after the release; the refusal goes with the allocation
        for env in ("nogetfd", "rtd"):
            with self.subTest(env=env, what="mapped"):
                out = self.probe("fulltable", env, "mapped")
                if out["kept"] == "1":  # a foreign connection's close freed the slot (check_unkept)
                    self.assertEqual(out["void1"], "ok_not_released", out)
                else:
                    self.assertEqual(out["unkept_with_id"], "1", out)
                    self.assertTrue(out["quiesce1"].startswith("err_unkept_export_(id_"), out)
                self.assertEqual((out["void2"], out["quiesce2"], out["kstate"]), ("ok_not_released", "ok_quiesced", "up"),
                                 "the refusal outlived the allocation: %s" % out)

    def test_a_handoff_refused_for_busy_senders_leaves_only_that_object_unkept(self):
        for env in ("nogetfd", "rtd"):
            for what in ("import", "export"):
                with self.subTest(env=env, what=what):
                    out = self.check_unkept("burst", env, what, "4_earlier_handoffs'_senders")
                    self.assertEqual(out["kept"], "4", out)

    def test_a_full_fd_table_with_pidfd_getfd_keeps_the_object(self):
        out = self.probe("fulltable", "none", "export")
        self.assertEqual((out["kept"], out["kstate"]), ("1", "up"), out)
        self.assertEqual((out["void1"], out["quiesce1"]), ("ok_not_released", "ok_quiesced"), out)

    # A shim fd held in a global is swapped to -1 before it is closed
    # (shim_fd_close): a fork at any instant sees the open fd or -1.

    def check_fork_at_close(self, case, what):
        out = self.probe(case)
        self.assertEqual(out["%s_num" % what], out["app_pipe_num"], "the app's pipe is not at the freed number: %s" % out)
        self.assertEqual(out["child_status"], "0", out)
        self.assertEqual(out["parent_pipe_ok"], "1", out)
        self.assertEqual(out["child_app_pipe_kept"], "1",
                         "the fork child's atfork handler closed the app's file at the %s's old number: %s" % (what, out))
        return out

    def test_fork_while_a_lease_ends_keeps_the_childs_app_file(self):
        self.check_fork_at_close("leasefork", "lease")

    def test_fork_while_a_failed_start_closes_its_socket_keeps_the_childs_app_file(self):
        out = self.check_fork_at_close("listenfork", "listen")
        self.assertEqual(out["listen_fd_after"], "-1", out)

    def test_shim_fds_in_globals_are_closed_only_through_shim_fd_close(self):
        """Source guard: a close() of a file-scope fd variable (static int
        x = -1, a static struct array with an fd field, a __thread copy)
        anywhere but in shim_fd_close fails, in every C file of the
        libraries."""
        bad, seen = [], set()
        for name in ("gpushare.c", "nvsnap_ibv.c", "nvsnap_rdma_users.c"):
            with open(os.path.join(F.SRC, name)) as f:
                src = f.read()
            src = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
            src = re.sub(r"//[^\n]*", "", src)
            names = set(re.findall(r"^static (?:__thread |volatile )*int (\w+) = -1;", src, re.M))
            names |= set(re.findall(r"^static struct \{[^}]*\bint fd;[^}]*\} (\w+)\[", src, re.M))
            seen |= names
            helper = re.search(r"^static void shim_fd_close\(int \*v\)\n\{.*?^\}", src, re.M | re.S)
            if helper:
                src = src[:helper.start()] + "\n" * helper.group(0).count("\n") + src[helper.end():]
            for m in re.finditer(r"\bclose\s*\(([^;]*?)\)\s*[;,)]", src):
                base = re.match(r"\s*\(?\s*(\w+)", m.group(1))
                if base and base.group(1) in names:
                    bad.append("%s:%d: close(%s)" % (name, src.count("\n", 0, m.start()) + 1, m.group(1)))
        self.assertTrue({"lease_fd", "listen_fd", "evs"} <= seen, "the guard no longer finds the shim's fd globals: %s" % seen)
        self.assertEqual(bad, [], "close of a shim fd global outside shim_fd_close: %s" % bad)

    # The IMEX OS events (review of b18bf8b55, item 1).

    def test_a_released_import_event_never_reaches_the_app_file_at_its_number(self):
        """release closes the event libcuda waits on; the app's pipe lands
        at its number; libcuda's thread then polls and ioctls on -1. The
        pipe is untouched (same file, its data unread) and the driver sees
        no request on it."""
        out = self.probe("evreuse")
        self.assertEqual((out["import_status"], out["event_open"], out["released_closed"]), ("0", "1", "1"), out)
        self.assertEqual(out["app_pipe"], out["event"], out)
        self.assertEqual((out["pipe_same"], out["pipe_data"]), ("1", "abc"), "the app's pipe was touched: %s" % out)
        self.assertEqual(out["poll"], "0", "libcuda's poll on -1 was given the app's pipe: %s" % out)
        self.assertNotEqual(out["seen_fd"], out["app_pipe"], "an ioctl on -1 reached the app's pipe: %s" % out)
        self.assertEqual(out["seen_fd"], "-1", out)
        self.assertNotEqual(out["new_event"], "-1", out)
        self.assertEqual(out["new_slot"], "0", "the new event is not in the released one's slot: %s" % out)

    def test_release_neither_waits_for_nor_refuses_a_use_of_an_import_event(self):
        """A use held when "release" comes: the release is ok at once; the
        number holds the shim's signalled eventfd until the use ends, which
        closes it (review of 9a6a65635)."""
        out = self.probe("evheld")
        self.assertEqual(out["held"], "1", out)
        self.assertTrue(out["release1"].startswith("ok_released"), out)
        self.assertLess(float(out["secs"]), 1.0, "release waited for the use: %s" % out)
        self.assertEqual(out["during_eventfd"], "1", "the number is not the shim's eventfd while used: %s" % out)
        self.assertEqual(out["closed_after"], "1", "the last use did not close the event: %s" % out)
        self.assertEqual((out["poll"], out["ioctl"]), ("0", "-1"), "the calls did not answer as on fd -1: %s" % out)

    def test_release_while_a_frozen_thread_waits_on_an_import_event(self):
        out = self.probe("evfreeze")
        if out.get("ptrace") == "denied":
            self.skipTest("ptrace of the probe's own thread denied here")
        self.assertEqual(out["import_status"], "0", out)
        self.assertTrue(out["release"].startswith("ok_released"), out)
        self.assertLess(float(out["secs"]), 1.0, "release waited for the frozen thread: %s" % out)
        self.assertEqual(out["frozen_eventfd"], "1", "the number was not the shim's eventfd while frozen: %s" % out)
        self.assertEqual(out["closed_after_thaw"], "1", out)
        self.assertLess(float(out["thaw_ms"]), 1000, "the thawed thread was not woken: %s" % out)
        self.assertEqual(out["app_pipe"], out["event"], out)
        self.assertEqual((out["pipe_same"], out["pipe_data"]), ("1", "abc"), "the app's pipe was touched: %s" % out)
        self.assertEqual((out["thread_r"], out["thread_revents"], out["thread_fd"]), ("0", "0", "-1"),
                         "the ppoll did not answer as on fd -1: %s" % out)
        self.assertGreater(float(out["thread_secs"]), 3.5, "the ppoll did not wait out its timeout: %s" % out)

    def test_1000_release_cycles_with_an_import_event_in_use(self):
        out = self.probe("evcycles")
        self.assertEqual((out["cycles_failed"], out["events_left_open"]), ("0", "0"), out)
        self.assertLess(float(out["worst_release_secs"]), 1.0, out)
        # One more: the wake eventfd, made with the first event, kept for the image.
        self.assertEqual(int(out["after"]), int(out["before"]) + 1, "fds left in the app's table: %s" % out)

    def test_load_subscribes_root_clients_on_libcudas_next_call_not_a_stored_number(self):
        out = self.probe("imexresub")
        self.assertEqual(out["at_create"], "1", out)
        self.assertEqual(out["load_subscribes_on_app_pipe"], "0", "load subscribed on the app's pipe: %s" % out)
        self.assertEqual(out["load_subscribes_at_once"], "0", out)
        self.assertEqual((out["on_next_call"], out["again_after"]), ("1", "0"), out)

    # Every int a library keeps beyond one call (file scope, __thread, a
    # struct field) whose name says it holds an fd number, by role. "owner":
    # the shim's own file, its only copy (closed through shim_fd_close or
    # with its object). "keeper": a number in the keeper's table, never the
    # app's. "handoff": a number held only while its owner waits on the
    # handoff it names. "identity": an app-owned number kept only as a key,
    # compared and printed, never handed to a call. "index": not an fd.
    FD_FIELDS = {
        ("gpushare.c", "evs", "fd"): "owner: the IMEX OS event; used only under a counted use (ev_use, ev_retire)",
        ("gpushare.c", "", "lease_fd"): "owner",
        ("gpushare.c", "", "ev_wake_fd"): "owner: the IMEX wake eventfd, kept for the image, forgotten in the child",
        ("gpushare.c", "", "listen_fd"): "owner",
        ("nvsnap_ibv.c", "vctx", "wake"): "owner: the context's eventfd, closed with it",
        ("gpushare.c", "ucopy", "slot"): "keeper",
        ("gpushare.c", "exp", "slot"): "keeper",
        ("gpushare.c", "kref", "slot"): "keeper",
        ("gpushare.c", "rref", "slot"): "keeper",
        ("gpushare.c", "", "kdrops"): "keeper",
        ("gpushare.c", "kwhose", "fd"): "keeper: the keeper's dup, given to its kwhose thread",
        ("gpushare.c", "kq", "num"): "handoff: the asker's number while it waits in kreq",
        ("gpushare.c", "kstart", "probe"): "handoff: the creator's number while it waits for the keeper",
        ("gpushare.c", "ksend", "fd"): "handoff: the sender thread's own dup",
        ("nvsnap_ibv.c", "kfile", "f"): "handoff: the context's numbers, handed over in the same call",
        ("gpushare.c", "rref", "fd"): "identity",
        ("gpushare.c", "import_ref", "slot"): "index: into evs, with its generation",
        ("gpushare.c", "stand_in_c", "slot"): "index: into evs, the use a cancelled stand-in ends",
        ("nvsnap_ibv.c", "vqp", "slot"): "index: into qslots",
        ("nvsnap_ibv.c", "vctx", "v"): "none: the context NCCL sees carries -1 for both numbers",
    }
    FD_NAME = re.compile(r"^(?:\w*fds?|fd\w*|\w*_fd\w*|wake|slot|num|probe|ev|evfd|sock\w*)$")

    @staticmethod
    def _c_source(name):
        with open(os.path.join(F.SRC, name)) as f:
            src = f.read()
        src = re.sub(r"/\*.*?\*/", lambda m: re.sub(r"[^\n]", " ", m.group(0)), src, flags=re.S)
        src = re.sub(r"//[^\n]*", lambda m: " " * len(m.group(0)), src)
        # A directive ends a statement (the declaration after it starts anew).
        return re.sub(r"^[ \t]*#(?:[^\n]*\\\n)*[^\n]*",
                      lambda m: ";" + re.sub(r"[^\n]", " ", m.group(0))[1:], src, flags=re.M)

    @staticmethod
    def _close_brace(src, i):
        d = 0
        for j in range(i, len(src)):
            d += {"{": 1, "}": -1}.get(src[j], 0)
            if d == 0:
                return j
        raise AssertionError("unbalanced braces at %d" % i)

    def _fd_fields(self, name):
        """(container, field, thread-local) of every int kept beyond a call
        whose name looks like an fd number, and every struct ibv_context
        copied by value (its cmd_fd and async_fd)."""
        src, out = self._c_source(name), set()

        def decls(body, key, thread):
            for d in re.sub(r"\{[^{}]*\}", ";", body).split(";"):
                d = re.sub(r"\[[^]]*\]|=[^,]*", "", d).strip()
                m = re.match(r"(?:volatile |unsigned |const )*int\s+([\w\s,*]+)$", d)
                for v in (m.group(1).replace("*", "").split(",") if m else []):
                    if self.FD_NAME.match(v.strip()):
                        out.add((key, v.strip(), thread))
                m = re.match(r"struct ibv_context\s+(\w+)$", d)
                if m:
                    out.add((key, m.group(1), thread))

        for m in re.finditer(r"\bstruct\s*(\w*)\s*\{", src):
            end = self._close_brace(src, m.end() - 1)
            var = re.match(r"\s*(\w+)", src[end + 1:])
            key = m.group(1) or (var.group(1) if var else "?")
            thread = "__thread" in src[src.rfind("\n", 0, m.start()) + 1:m.start()]
            decls(src[m.end():end], key, thread)
            for inner in re.finditer(r"struct\s*\{([^{}]*)\}\s*(\w+)", src[m.end():end]):
                decls(inner.group(1), "%s.%s" % (key, inner.group(2)), thread)
        top, i = [], 0  # file scope: every brace block blanked
        while i < len(src):
            if src[i] == "{":
                i = self._close_brace(src, i) + 1
                top.append(";")
                continue
            top.append(src[i])
            i += 1
        for st in "".join(top).split(";"):
            st = st.strip()
            m = re.match(r"(?:static\s+)?((?:__thread\s+|volatile\s+|unsigned\s+)*)int\s+([^()]+)$", st)
            for v in (re.sub(r"\[[^]]*\]|=[^,]*", "", m.group(2)).split(",") if m else []):
                if self.FD_NAME.match(v.strip()):
                    out.add(("", v.strip(), "__thread" in m.group(1)))
            m = re.match(r"VEC\(int,\s*(\w+)\)", st)
            if m:
                out.add(("", m.group(1), False))
        return out

    def test_no_fd_number_is_kept_outside_its_owning_slot(self):
        """Source guard (review of b18bf8b55, item 1): every fd number a
        library keeps beyond one call is in FD_FIELDS, by role; a new one
        fails until it is classified. No thread keeps an fd number (a
        thread-local copy outlived the slot's close: import_ev). The IMEX
        event's slot is read only by ev_use (under the use count release
        waits on), import_event and release's shim_fd_close; an identity
        key is only compared or printed."""
        found = set()
        for name in ("gpushare.c", "nvsnap_ibv.c", "nvsnap_rdma_users.c"):
            for key, field, thread in self._fd_fields(name):
                role = self.FD_FIELDS.get((name, key, field), "")
                found.add((name, key, field))
                self.assertTrue(role, "%s: %s.%s holds an fd number outside a classified slot (FD_FIELDS)"
                                % (name, key or "<file scope>", field))
                self.assertFalse(thread and not role.startswith("index"),
                                 "%s: thread-local %s.%s keeps an fd number" % (name, key, field))
        self.assertEqual(set(self.FD_FIELDS) - found, set(), "FD_FIELDS lists what the sweep no longer finds")
        src = self._c_source("gpushare.c")
        funcs = [(m.start(), m.group(1)) for m in re.finditer(r"^[a-z_][^;{(=]*?\b(\w+)\(", src, re.M)]

        def func_at(pos):
            return [n for p, n in funcs if p < pos][-1]
        uses = [(func_at(m.start()), src[src.rfind("\n", 0, m.start()):src.find("\n", m.end())].strip())
                for m in re.finditer(r"\bevs\[[^]]*\]\.fd\b", src)]
        self.assertEqual({f for f, _ in uses}, {"ev_use", "ev_drop", "ev_retire", "import_event", "shim_reset"},
                         "the IMEX event's number is read outside its helpers: %s" % uses)
        self.assertTrue(all(re.search(r"__atomic_(load|store)_n\(&evs\[|shim_fd_close\(&evs\[|evs\[i\]\.fd = -1;", l)
                            for _, l in uses),
                        "the IMEX event's number used other than loaded, stored or closed by shim_fd_close: %s" % uses)
        for m in re.finditer(r"\brrefs\[[^]]*\]\.fd\b", src):
            stmt = src[max(src.rfind(c, 0, m.start()) for c in ";{}") + 1:src.find(";", m.end())]
            self.assertTrue(re.match(r"\s*==", src[m.end():]) or stmt.strip().startswith("snprintf("),
                            "an identity key (rrefs[].fd) is used as an fd: %s" % stmt.strip())
        ibv = self._c_source("nvsnap_ibv.c")
        self.assertEqual(re.findall(r"c->v\.(?:cmd|async)_fd = ([^;]*);", ibv), ["-1", "-1"])
        self.assertNotRegex(src, r"\bimport_ev\b", "a thread-local copy of the IMEX event's number came back")

    # Import events at "release" (review of 118d552af: G1, external P1 = G4).

    def test_a_poll_in_the_retire_window_answers_as_on_fd_minus_1(self):
        """release pauses after the wake is at the event's number, before
        its use ends; a thread that starts poll(-1, 1000 ms) then, and the
        one whose use the wake was for, answer as on fd -1: 0, no POLLIN
        (review of 118d552af, G1)."""
        for _ in range(5):
            out = self.probe("evwindow")
            self.assertEqual(out["wake_at_number"], "1", out)
            self.assertEqual((out["poll"], out["revents"]), ("0", "0"), "a false import event: %s" % out)
            self.assertGreaterEqual(float(out["secs"]), 0.9, out)
            self.assertEqual((out["holder_poll"], out["holder_revents"], out["closed_after"]), ("0", "0", "1"), out)

    def test_retire_rounds_against_libcuda_like_threads_give_no_false_event(self):
        """1000 retire rounds against 4 libcuda-like threads and an app
        thread, under 96 fds, 3 runs: no stand-in call returns an event
        (the device is a FIFO nobody writes), no app pipe changes, no event
        is left open; the shim keeps one fd more (its wake eventfd)."""
        for _ in range(3):
            out = self.probe("evstress", "1000", "4")
            self.assertEqual((out["false_results"], out["app_lost"], out["events_left_open"], out["pipe2"]),
                             ("0", "0", "0", "1"), out)
            self.assertEqual(int(out["after"]), int(out["before"]) + 1, "fds left beyond the wake eventfd: %s" % out)

    def test_release_with_a_full_fd_table_never_answers_ok_with_a_device_file_left(self):
        """The external review's shape: one waiter, two idle events, room
        for the control connection only. release needs no new fd (the wake
        exists since the first event): ok, no device file left at any
        event's number, the waiter's number holds the wake."""
        out = self.probe("evfull")
        self.assertEqual(out["quiesce"][:2], "ok", out)
        self.assertTrue(out["release"].startswith("ok_released") or out["release"].startswith("err"), out)
        if out["release"].startswith("ok"):
            self.assertEqual((out["dev_files_at_release"], out["wake_at_waiters_number"]), ("0", "1"), out)
        self.assertEqual((out["thread_r"], out["thread_revents"], out["dev_files_after"]), ("0", "0", "0"), out)

    def test_a_waiter_inside_the_kernels_poll_at_release_answers_as_on_fd_minus_1(self):
        """release comes before the freeze: a thread inside the kernel's
        ppoll on its event is not frozen. Without a freeze it waits out its
        timeout on the device file (0); with the tool's freeze and thaw its
        ppoll restarts on the wake and answers as on fd -1 (0 after its
        4 s). Never POLLIN; the number is closed when it returns."""
        for mode in ("nofreeze", "freeze"):
            out = self.probe("evrelfreeze", mode)
            if out["froze"] != "1":
                self.skipTest("ptrace denied here")
            self.assertTrue(out["release"].startswith("ok"), out)
            self.assertLess(float(out["release_secs"]), 1.0, out)
            self.assertEqual(out["wake_at_number"], "1", out)
            self.assertEqual((out["thread_r"], out["thread_revents"], out["thread_fd"], out["closed_after"]),
                             ("0", "0", "-1", "1"), "%s: %s" % (mode, out))
            self.assertGreaterEqual(float(out["thread_secs"]), 3.8, out)

    def test_a_waiter_cancelled_in_its_wait_100_times_pins_no_import_slot(self):
        """pthread_cancel of a thread in the intercepted ppoll ends its use
        of the import event: after 100 cancel + release cycles no slot is
        pinned and a new import gets an event (external review of
        118d552af: 16 cycles pinned all 16 slots)."""
        out = self.probe("evcancel")
        self.assertEqual((out["release_failed"], out["slots_pinned"], out["last_import_status"]), ("0", "0", "0"), out)
        self.assertNotEqual(out["last_event"], "-1", out)

    # "quiesce" right after a socket handoff (review of 118d552af, G2).

    def test_quiesce_right_after_a_handoff_with_many_app_fds_never_fails_the_capture(self):
        """Where pidfd_getfd is denied, a handoff's sender closes its copy
        of the app's table after its answer. A quiesce right after waits
        for it (a bounded time) and answers ok: at 5000 and 20000 app fds,
        imports and exports, 0 replies the tool would not retry."""
        for env in ("nogetfd", "rtd"):
            for what in ("imp", "exp"):
                for fds in ("5000", "20000"):
                    out = self.probe("qbusy", env, what, "100", "0", fds)
                    self.assertEqual((out["tool_fails"], out["tool_retries"], out["ok"]), ("0", "0", "100"),
                                     "%s %s %s: %s" % (env, what, fds, out))

    def test_quiesce_with_a_sender_that_does_not_finish_answers_busy_the_tool_retries(self):
        """A sender held before its close: quiesce waits its bound, then
        answers "err busy (keeper: ...)", the form the tool retries."""
        out = self.probe("qbusy", "nogetfd", "imp", "2", "1")
        self.assertEqual((out["tool_fails"], out["tool_retries"]), ("0", "2"), out)

    # The fork contract (docs/design/GPUSHARE.md).

    def test_an_app_atfork_handler_before_or_after_the_shims_keeps_its_files(self):
        """An app's atfork child handler, registered before or after the
        shim's, closes every inherited fd and puts pipes at the shim's
        numbers (control socket, lease pidfd, import event). Each pipe
        is the app's when fork returns and works in the exec'd shell
        (external review of 118d552af, P1)."""
        for order in ("before", "after"):
            out = self.probe("atforkorder", order)
            self.assertEqual(out.get("child_pipes_kept"), "3/3", "%s: %s" % (order, out))
            self.assertEqual(out.get("exec_status"), "0", "%s: the exec'd shell lost a pipe: %s" % (order, out))

    def test_atfork_keeps_app_open_aliased_in_parent_and_child(self):
        """After fork the parent retires its event. Both it and an earlier
        child handler then dup the same application open of that device onto
        the event number. Even a matching parent cannot authorize a close."""
        for env in ("none", "nokcmp"):
            with self.subTest(env=env):
                out = self.probe("afoalias", env)
                self.assertEqual(out.get("parent_match"), "1" if env == "none" else "0", out)
                self.assertEqual(out.get("child_kept_alias"), "1", out)

    def test_an_app_atfork_handler_that_reopens_the_shims_files_keeps_its_own(self):
        """An app's atfork child handler, run before the shim's, opens a
        pidfd of the lease holder at the lease's number and the GPU device
        file at an import event's, and an eventfd with the wake's count at
        the wake's. All three must still be the app's when fork returns
        (external review of 7afd585fe, P2)."""
        out = self.probe("afoopen")
        self.assertEqual(out.get("lease_pid"), "set", out)
        self.assertEqual(out.get("child_app_files_kept"), "3/3", out)

    def test_quiesce_after_fork_or_raw_fork_whose_first_call_is_an_import(self):
        """fork and _Fork, the child's first shim call an import (it is
        counted in the memory gate before the lazy reset of a _Fork child
        runs): both quiesces in the child answer ok and the gate's count
        ends at 0 (external review of 7afd585fe, P2)."""
        for how in ("fork", "rawfork"):
            out = self.probe("forkq", how)
            self.assertEqual(out.get("child"), "done", "%s: %s" % (how, out))
            self.assertEqual(out.get("import"), "0", "%s: %s" % (how, out))
            for q in ("quiesce1", "quiesce2"):
                self.assertTrue(out.get(q, "").startswith("ok"), "%s %s: %s" % (how, q, out))
            self.assertEqual(out.get("inflight"), "0", "%s: %s" % (how, out))

    LOCKS = ("mu", "imex_mu", "untracked_mu", "sync_mu", "gate_mu", "kmu", "klmu", "ksmu", "kqmu", "kdmu", "khand_mu",
             "rmu", "smu", "nccl_mu")

    def test_a_fork_while_another_thread_holds_any_shim_lock_never_blocks_the_child(self):
        """fork and _Fork while another thread holds each lock of the
        shim's, before the first import (the keeper has not started): the
        child imports, exports, holds, quiesces and resumes within 20 s
        (external review of 118d552af: kmu at fork; F5; G5)."""
        bad = []
        for lock in self.LOCKS:
            for how in ("fork", "rawfork"):
                out = self.probe("forklock", lock, how)
                if out.get("child") != "done" or out.get("import") != "0" or out.get("export") != "0" or \
                        not out.get("hold", "").startswith("ok") or out.get("quiesce", "none") == "none" or \
                        not out.get("resume", "").startswith("ok"):
                    bad.append(out)
        self.assertEqual(bad, [], "a fork child blocked on, or failed past, an inherited lock")

    def test_fork_ucx_child_releases_and_rebuilds_with_fresh_locks(self):
        for lock in ("mu", "ux_mu", "ux_gate_mu", "ux_holder_mu", "ux_lib_mu"):
            for how in ("fork", "rawfork"):
                with self.subTest(lock=lock, how=how):
                    out = self.probe("forkucx", lock, how)
                    self.assertEqual((out.get("destroyed"), out.get("rebuilt")), ("1", "1"), out)

    def test_fork_ucx_early_child_handler_keeps_its_own_context(self):
        out = self.probe("forkucx", "ux_mu", "fork", "early")
        self.assertEqual((out.get("destroyed"), out.get("rebuilt")), ("1", "1"), out)

    def test_fork_ucx_child_refuses_inherited_handles_and_resumes(self):
        for mode in ("live", "device", "active", "config"):
            for how in ("fork", "rawfork"):
                with self.subTest(how=how, mode=mode):
                    out = self.probe("forkucx", "mu", how, mode)
                    self.assertEqual(out.get("stale"), "0", out)
                    self.assertTrue(out["hold"].startswith("ok"), out)
                    self.assertTrue(out["quiesce"].startswith("err_UCX"), out)
                    self.assertTrue(out["resume"].startswith("ok"), out)

    def test_fork_ucx_close_does_not_replace_a_child_fd(self):
        for how, mode in (("fork", "close"), ("rawfork", "close"), ("rawfork", "threads")):
            with self.subTest(how=how, mode=mode):
                out = self.probe("forkucx", "ux_mu", how, mode)
                self.assertEqual(out.get("closed"), "1", out)

    def test_threads_of_a_raw_fork_child_enter_the_shim_at_once(self):
        """Four threads of a _Fork child enter the shim at once, kmu held in
        the parent at the _Fork: one resets, the others wait, all work
        (review of 118d552af, G5)."""
        for _ in range(20):
            out = self.probe("rawfork4")
            self.assertEqual((out.get("child"), out.get("threads_ok")), ("done", "4"), out)

    def check_armed_void(self, env, mode, fill=0):
        out = self.probe("armvoid", env, str(mode), str(fill))
        steps = out["steps"]
        self.assertIn("release=ok_released", steps, out)
        self.assertTrue(out["armed_void"].startswith("ok"), "the armed void failed (the tool's VOID_FAILED): %s" % out)
        self.assertEqual(out["senders_at_freeze"], "0", "a handoff sender ran into the freeze: %s" % out)
        self.assertLess(float(out["void_secs"]), 1.0, out)
        self.assertEqual(out["late_import"], "0", "the import did not finish after resume: %s" % out)
        return out

    def test_an_import_after_quiesce_hands_off_only_after_resume_held_sender(self):
        """pidfd_getfd denied: an import after the release waits at the
        memory gate, so the tool's freeze cannot stop its handoff sender
        in its close and the armed void answers ok (the review of
        3acc0e46e, H1, with the close hook)."""
        for env in ("nogetfd", "rtd"):
            with self.subTest(env=env):
                out = self.check_armed_void(env, 1)
                self.assertEqual(out["waiting_at_gate"], "1", out)

    def test_an_import_after_quiesce_hands_off_only_after_resume_no_hook(self):
        """As above with no hook: the freeze is taken the moment a sender
        is counted (or the import waits at the gate), at 1000 app fds."""
        self.check_armed_void("rtd", 2, 1000)

    def test_an_import_after_quiesce_does_not_reach_the_driver_unrecorded(self):
        """An app import after "quiesce" and "void 0", then "release": the
        import waits before libcuda's call (the gate is around the whole
        entry point), or release refuses it; never a driver import that
        release does not see (the review of 71f3f4df9, J1)."""
        for env in ("none", "rtd"):
            with self.subTest(env=env):
                out = self.probe("postqimp", env)
                refused = "no_known_exporter" in out["release"]
                waited = (out["driver_import_before_release"], out["import_returned_before_release"]) == ("0", "0")
                self.assertTrue(refused or waited, "an import reached the driver after quiesce, unseen by release: %s" % out)
                self.assertEqual((out["late_import"], out["driver_imports"]), ("0", "1"), out)

    def test_a_verbs_file_opened_after_quiesce_starts_no_sender_and_is_refused(self):
        """pidfd_getfd denied, no verbs device open at quiesce: NCCL's
        first device opened after "void 0" starts no handoff sender, and
        "release" refuses it, naming the file; after resume every quiesce
        refuses while it lives, and not once NCCL closes it (J2)."""
        for env in ("nogetfd", "rtd"):
            with self.subTest(env=env):
                out = self.probe("postqrdma", env)
                self.assertEqual(out["senders"], "0", out)
                self.assertIn("err_unkept_verbs_file", out["release"], out)
                self.assertIn("opened_after", out["release"], out)
                # The rollback's unarmed "void" refuses it too: the tool takes that as
                # nothing released (test_fd_identity.py, lateverbs).
                self.assertTrue(out["rollback_void"].startswith("err_unkept_verbs_file"), out)
                self.assertIn("err_unkept_verbs_file", out["quiesce_while_open"], out)
                self.assertEqual(out["quiesce_after_close"], "ok_quiesced", out)

    def test_a_verbs_file_opened_after_release_leaves_the_armed_void_ok(self):
        """As armvoid, the late open a verbs file (J2): with the sender
        held in its close (or none, the freeze the moment one is counted),
        the armed void answers ok, so the tool's rollback runs; the next
        quiesce refuses the unkept file."""
        for env, mode, fill in (("nogetfd", 1, 0), ("rtd", 1, 0), ("nogetfd", 2, 1000), ("rtd", 2, 1000)):
            with self.subTest(env=env, mode=mode):
                out = self.probe("armvoid", env, str(mode), str(fill), "rdma")
                self.assertIn("release=ok_released", out["steps"], out)
                self.assertTrue(out["armed_void"].startswith("ok"), "the armed void failed (VOID_FAILED): %s" % out)
                self.assertEqual(out["senders_at_freeze"], "0", out)
                self.assertLess(float(out["void_secs"]), 1.0, out)
                self.assertTrue(out["resume"].startswith("ok"), out)
                self.assertIn("err_unkept_verbs_file", out["next_quiesce"], out)

    def test_control_thread_survives_a_full_fd_table_at_accept(self):
        """External review 2026-12-14 (P1): with the app's table full after
        "hold", the control thread's accept fails (EMFILE). It must keep
        serving: once numbers are free, the queued "resume" is answered and
        the launches run, and later requests are served too."""
        out = self.probe("ctlemfile")
        self.assertEqual(out["held_while_full"], "1", out)
        self.assertEqual(out["resume_rc"], "0", "resume was never answered: %s" % out)
        self.assertTrue(out["resume"].startswith("ok"), out)
        self.assertLess(float(out["resume_secs"]), 5.0, out)
        self.assertEqual((out["next_rc"], out["next"]), ("0", "ok_held"), out)

    def test_a_restored_imex_import_taking_the_last_two_numbers_leaves_resume_served(self):
        """After "hold" two numbers are left and the first restored IMEX
        import takes both (wake and device file). A request from another
        process then meets accept's EMFILE; once numbers are free it is
        answered, the launches run, and later requests are answered. Also
        with the holder dying while the table is full (external review
        2026-12-14 pass 22, P1-3)."""
        for how in ("resume", "holderdeath"):
            out = self.probe("imexfull", how)
            self.assertEqual((out["held"], out["full"], out["still_full"], out["ev_import"]), ("1", "1", "1", "0"),
                             "%s: the setup did not fill the table: %s" % (how, out))
            self.assertEqual(out.get("req_rc"), "0", "%s: the request was not answered: %s" % (how, out))
            self.assertTrue(out["req"].startswith("ok"), "%s: %s" % (how, out))
            self.assertEqual(out["launches_open"], "1", "%s: launches stay held: %s" % (how, out))
            self.assertEqual((out["next_rc"], out["next"]), ("0", "ok_held"), "%s: %s" % (how, out))
            self.assertTrue(out["next_resume"].startswith("ok"), "%s: %s" % (how, out))
            if how == "holderdeath":
                self.assertEqual(out["holder_status"], "0", out)

    def test_fork_child_never_reads_a_vector_mid_resize(self):
        for vector in ("imports", "exports", "multicast"):
            for how in ("fork", "rawfork"):
                with self.subTest(vector=vector, how=how):
                    out = self.probe("forkgrow", vector, how)
                    self.assertEqual(out["status"], "0", out)

    def test_a_release_whose_wake_could_not_be_placed_retires_the_event_on_the_next(self):
        """The wake cannot be put at an in-use event's number (above a
        lowered fd limit): release fails, the tool rolls back. The next
        release must put the wake there (ok released, no GPU device file at
        the number), not skip an event marked retired by the failed one
        during the rollback."""
        out = self.probe("evretry")
        self.assertGreaterEqual(int(out["event"]), 96, out)
        self.assertTrue(out["release1"].startswith("err_release:_import_event"), out)
        self.assertEqual(out["ckpt1"], "0", "failed release marked live memory for replacement: %s" % out)
        self.assertTrue(out["load"].startswith("ok_loaded_0_"), out)
        self.assertTrue(out["remap"].startswith("ok_remapped"), out)
        self.assertEqual(out["allocs"], "1", out)
        self.assertTrue(out["rollback"].startswith("ok"), out)
        self.assertTrue(out["release2"].startswith("ok_released"), out)
        self.assertEqual(out["ckpt2"], "1", out)
        self.assertEqual(out["wake_at_event"], "1", out)
        self.assertEqual(out["device_at_event_after_release2"], "0",
                         "release answered ok with the GPU device file at the event's number: %s" % out)
        self.assertEqual(out["dev_open_after_use"], "0", out)

    def test_two_releases_of_one_variable_close_the_shims_file_once_and_never_the_apps(self):
        """Two shim threads release the same variable at once while the app
        puts its file at the number as soon as it is free: the shim's file
        is closed once, the app's never (the swap in shim_fd_close)."""
        out = self.probe("closerace")
        self.assertEqual(out["app_closes"], "0", "a shim close hit the app's file: %s" % out)
        self.assertEqual(out["shim_closed_once"], "1000", out)
        self.assertEqual(out["app_file_intact"], out["app_reused"], out)
        self.assertGreater(int(out["app_reused"]), 900, "the app rarely reused the number: %s" % out)
        self.assertEqual(out["after"], out["before"], "fds left over: %s" % out)

    def test_1000_cycles_with_the_wake_drained_leak_no_fd(self):
        """The app reads the wake at a retired event's number each cycle
        (the first read drains it). Neither the application nor its fork
        child should accumulate descriptors across cycles."""
        out = self.probe("evdrain")
        self.assertEqual(out["cycles_failed"], "0", out)
        self.assertEqual(out["wake_at_number"], "1000", "the wake was not at the event's number: %s" % out)
        # Read at every number; the first read drains it (no one signals it again).
        self.assertEqual(out["wake_reads"], "1", out)
        # The wake eventfd, made with the first event, kept for the image.
        self.assertEqual(int(out["after"]), int(out["before"]) + 1, "fds left in the app's table: %s" % out)
        self.assertEqual(out["child_wake_left_open"], "1", "the child closed the drained wake: %s" % out)
        self.assertEqual((out["child_fds_min"], out["child_fds_max"]), (out["child_fds_first"],) * 2,
                         "the fork child's fd count changed across cycles: %s" % out)

    def test_a_fork_child_forgets_its_import_events_and_exec_closes_them(self):
        for env in ("none", "nokcmp"):
            with self.subTest(env=env):
                out = self.probe("evfork", env)
                self.assertEqual(out["parent_open"], "1", out)
                self.assertEqual((out["child_reset"], out["child_cloexec"]), ("1", "1"), out)

    def test_child_without_atfork_handlers_forgets_the_inherited_lease(self):
        """_Fork runs no atfork handler: the child's first start_ctl sees the
        pid change and forgets the inherited lease and control socket
        (never closes them), so its own file at the lease's old number
        survives its first hold (review of 35c526d73, F4)."""
        out = self.probe("rawfork")
        self.assertEqual(out["child_status"], "0", "the _Fork child did not finish (hung: killed): %s" % out)
        self.assertEqual((out["child_inherited_lease_open"], out["app_file_at"]), ("1", out["lease_num"]), out)
        self.assertEqual(out["child_app_file_kept"], "1", "the child closed its own file at the inherited lease's number: %s" % out)
        self.assertEqual((out["child_hold"], out["child_resume_ok"]), ("ok_held", "1"), out)

    def test_child_without_atfork_handlers_starts_a_keeper_of_its_own(self):
        """_Fork: the child inherits the parent's keeper state (up, the
        parent keeper's tid) and no keeper. Its first export and import are
        kept at once by a keeper of its own, never left waiting 2 s for the
        parent's and broken (review of b18bf8b55, item 2)."""
        out = self.probe("rawkeeper")
        self.assertEqual(out["child_status"], "0", "the _Fork child did not finish (hung: killed): %s" % out)
        self.assertEqual((out["parent_kstate"], out["child_inherited_kstate"]), ("up", "up"), out)
        self.assertEqual((out["child_export"], out["child_import"]), ("0", "0"), out)
        self.assertEqual((out["child_export_kept"], out["child_import_kept"]), ("1", "1"), out)
        self.assertLess(float(out["child_export_secs"]), 1.0, "the child waited for its parent's keeper: %s" % out)
        self.assertLess(float(out["child_import_secs"]), 1.0, out)
        self.assertEqual((out["child_kstate"], out["child_keeper_own"], out["child_refused"]), ("up", "1", "0"), out)
        self.assertEqual(out["parent_kstate_after"], "up", out)

    def test_fork_child_forgets_inherited_control_fds_before_app_code(self):
        for env in ("none", "nokcmp"):
            with self.subTest(env=env):
                out = self.probe("forkchild", env)
                self.assertEqual(out["child_status"], "0", out)
                self.assertEqual((out["child_reset"], out["child_cloexec"]), ("1", "1"), out)
                self.assertEqual(out["child_pipe_kept"], "1", "the child's first use closed its file: %s" % out)
                self.assertEqual(out["child_ctl"], "1", "the child's own control socket did not answer: %s" % out)
                self.assertEqual(out["parent_ctl"], "1", out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
