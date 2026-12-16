#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A number NCCL's verbs file had, reused by another verbs file, still counts.

The pauses (mx-pause, nixl-pause) and "quiesce" leave NCCL's RDMA files to
"release", which closes them: libnvsnap_ibv lists them (nvsnap_ibv_fds).
A file number is not a file. If NCCL's file is closed behind the library's
back and another verbs file is opened at the same number, the number alone
makes that file look like NCCL's: the check passes, "release" closes only
what the library holds, and CRIU fails on the other file after the
workload has stopped. The library lists a number only while it is still
the file it opened there, so the check counts the other file and the
capture is refused before anything is released. The library's own copy of
each file (the pin it compares with) is a number too: the app can close it
and get the number back for a socket. The library closes a pin only while
kcmp proves it is still the open file NCCL's number holds (and it is still
close-on-exec, of the same file), and "release" refuses before closing
anything when a number is not NCCL's file any more. A copy it cannot prove
once taints the process: no later capture goes ahead.

No NIC and no root: the real libnvsnap_ibv runs over test_ibv.py's fake
libibverbs, whose device file is a file in a temporary directory that
stands for /dev/infiniband's (FAKE_UVERBS), with a timerfd for its event
file (test_rdma_nccl.py's rdma_defines). The test checks that

  * NCCL's files alone pass the check, mx-pause and "quiesce";
  * NCCL's device file closed behind the library and its number reused by
    another verbs file counts, and mx-pause and "quiesce" refuse, with
    NCCL's device still open (nothing released);
  * the same through the library (ibv_close_device, then the number
    reused) counts;
  * another file on NCCL's file (a dup) counts;
  * "release" leaves no file of NCCL's device open (the library's
    copies of NCCL's files close with them), and refuses before closing
    anything when a number holds another file;
  * NCCL's device file, or the library's copy of it, closed behind the
    library and its number reused for the app's socket: the checks and
    "release" refuse, and the socket stays open;
  * after a close_range over everything the device opened, with the app's
    live sockets at the library's old numbers, ibv_close_device closes
    none of them;
  * gpushare's list of NCCL's files is as long as the library's: 16, 17
    and 24 contexts pass mx-pause and "quiesce" on NCCL's files alone;
  * with kcmp denied (a seccomp filter, as RuntimeDefault denies it),
    mx-pause and "quiesce" refuse before anything is released, named
    "fd-identity-unavailable" (the export checks moved to the keeper with
    #4189: test_fd_identity.py, T1 to T7);
  * with kcmp denied, the app's own open of the device at the number of
    the library's copy is left open when NCCL closes its device;
  * with kcmp denied from the start, ten open/close cycles of NCCL's
    device leave no file behind, nor does a close with the fd table full:
    the library makes no copy it cannot prove;
  * once a copy could not be proven, every later mx-pause, "quiesce" and
    nixl-pause refuses, named, before anything stops, even after NCCL
    opens its device again;
  * another process's NCCL file, received by SCM_RIGHTS into the numbers
    close_range freed: quiesce refuses and the files stay open; received
    MSG_CMSG_CLOEXEC, it cannot be told from NCCL's (a known limit, pinned
    as it is: "release" closes it, then dooms the process on the RDMA
    left);
  * an epoll at the number of the library's copy of NCCL's event file (an
    anonymous inode with the same st_dev/st_ino) is never closed, nor are
    close-on-exec dups of one app epoll at both NCCL's event-file number
    and the copy's ("release" refuses: kcmp matches the two, but the
    anonymous-inode kind is not the event file's);
  * NCCL's device file and the library's copy both replaced by sockets
    before quiesce: quiesce refuses (not the release after the fence),
    so NCCL's verbs calls are not held for good;
  * the library's copies never take 0, 1 or 2 (a process that closed
    them before "load" re-opens NCCL's devices);
  * end to end, nixl-pause in a vLLM worker refuses the reused number and
    passes with NCCL's files alone, with 17 devices too.

Run: python3 -I tests/gpushare/host/test_rdma_fd_reuse.py
(IBV_INC names the directory with infiniband/verbs.h; default /usr/include.
CUDA_INC names the one with cuda.h; default /usr/local/cuda/include.)
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_ibv import CUDA_INC, FAKE, FAKE_MAP, IBV_INC, SRC  # noqa: E402
from test_nixl_host import WORKER as NIXL_WORKER  # noqa: E402
from test_rdma_nccl import STUB, rdma_defines  # noqa: E402

# argv: CASE LIBNVSNAP_IBV FAKE_LIBIBVERBS. Opens one device through the
# library, as NCCL does (K of them for "many:K"), then, as CASE says:
#   owned    nothing else
#   many:K   nothing else
#   reuse    closes NCCL's device file behind the library, and opens
#            another file on the device at the same number (and, after the
#            checks, "release")
#   sockreuse  the same, with the app's socket at the number (and, after
#            the checks, "release"; prints whether the socket is open)
#   pinsock  the same, at the number of the library's copy of NCCL's
#            device file
#   sockets  close_range over every file opening the device made, then
#            the app's sockets at the
#            library's numbers, then ibv_close_device; prints how many of
#            the sockets are still open
#   closed   closes NCCL's device (ibv_close_device), and opens another
#            file on the device at the number its file had
#   dup      another file on NCCL's file (dup), at another number
#   suspend  "release" (nvsnap_ibv_suspend), then counts every RDMA file
#            left, NCCL's included
#   denied   kcmp denied (a seccomp filter), as a RuntimeDefault profile does
# then prints the pause's count, whether mx-pause and "quiesce" passed,
# and how many devices are still open in the fake verbs.
PROBE = r"""
#include "gpushare.c"
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <stddef.h>
#include <sys/prctl.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/resource.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>

/* As a seccomp profile that denies kcmp (RuntimeDefault without
 * CAP_SYS_PTRACE): EPERM. */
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

/* Only the library's commands (do_py, do_quiesce) and their replies: not
 * its internal scan, whose shape other changes may move. */
enum { MAX_FDS = 256 };

static int nth_dev_fd(int (*fds)(int *, int), int nth)
{
    int v[MAX_FDS], n = fds(v, MAX_FDS);
    char p[64], l[512], want[512];
    snprintf(want, sizeof(want), "%s/uverbs0", getenv("IBDIR"));
    for (int i = 0; i < n && i < MAX_FDS; i++) {
        snprintf(p, sizeof(p), "/proc/self/fd/%d", v[i]);
        ssize_t k = readlink(p, l, sizeof(l) - 1);
        if (k > 0 && (l[k] = 0, !strcmp(l, want)) && !nth--) return v[i];
    }
    return -1;
}

/* NCCL's device file: listed first, the library's copy of it next. */
static int nccl_dev_fd(int (*fds)(int *, int)) { return nth_dev_fd(fds, 0); }

/* A live socket at fd (a socketpair's end; the other is closed). */
static void sock_at(int fd)
{
    int sv[2];
    if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) exit(6);
    if (sv[0] != fd && dup2(sv[0], fd) != fd) exit(6);
    if (sv[0] != fd) close(sv[0]);
    if (sv[1] != fd) close(sv[1]);
}

static int count_fds(void)
{
    int n = 0;
    DIR *d = opendir("/proc/self/fd");
    if (!d) exit(8);
    while (readdir(d)) n++;
    closedir(d);
    return n;
}

/* Fill the fd table (a limit just above the highest open number) and
 * return how many were opened into fill[]; unfill closes them. Exits 7
 * when the table is not full (one more open does not fail with EMFILE):
 * the caller would test nothing. */
static int fill_fds(int *fill, int max)
{
    struct rlimit rl;
    int top = 0, nf = 0;
    if (getrlimit(RLIMIT_NOFILE, &rl)) exit(6);
    for (int fd = 0; fd < 1024; fd++) if (fcntl(fd, F_GETFD) >= 0) top = fd;
    rl.rlim_cur = top + 5;
    if (setrlimit(RLIMIT_NOFILE, &rl)) exit(6);
    for (int f; nf < max && (f = open("/dev/null", O_RDONLY)) >= 0;) fill[nf++] = f;
    int more = open("/dev/null", O_RDONLY);
    if (more >= 0 || errno != EMFILE) {
        fprintf(stderr, "fill_fds: the fd table is not full after %d opens (%s)\n", nf,
                more >= 0 ? "one more open succeeded" : strerror(errno));
        exit(7);
    }
    return nf;
}

static int sock_live(int fd)
{
    int t;
    socklen_t tl = sizeof(t);
    return !getsockopt(fd, SOL_SOCKET, SO_TYPE, &t, &tl) && t == SOCK_STREAM;
}

/* Every RDMA file open (device files and event files), NCCL's included. */
static int rdma_open(void)
{
    char p[300], l[512];
    int n = 0;
    DIR *d = opendir("/proc/self/fd");
    if (!d) exit(8);
    for (struct dirent *e; (e = readdir(d));) {
        snprintf(p, sizeof(p), "/proc/self/fd/%s", e->d_name);
        ssize_t k = readlink(p, l, sizeof(l) - 1);
        if (k <= 0) continue;
        l[k] = 0;
        n += !strncmp(l, GPUSHARE_RDMA_DIR, strlen(GPUSHARE_RDMA_DIR)) || !strcmp(l, GPUSHARE_RDMA_EVENT);
    }
    closedir(d);
    return n;
}

/* What each file number below MAX_FDS is: 0 nothing, 1 a device file,
 * 2 a verbs event file, 3 an eventfd, 4 anything else. */
static void fd_kinds(char *k)
{
    char p[300], l[512];
    memset(k, 0, MAX_FDS);
    DIR *d = opendir("/proc/self/fd");
    if (!d) exit(8);
    for (struct dirent *e; (e = readdir(d));) {
        int fd = atoi(e->d_name);
        if (e->d_name[0] == '.' || fd == dirfd(d) || fd >= MAX_FDS) continue;
        snprintf(p, sizeof(p), "/proc/self/fd/%s", e->d_name);
        ssize_t n = readlink(p, l, sizeof(l) - 1);
        if (n <= 0) continue;
        l[n] = 0;
        k[fd] = !strncmp(l, GPUSHARE_RDMA_DIR, strlen(GPUSHARE_RDMA_DIR)) ? 1 : !strcmp(l, GPUSHARE_RDMA_EVENT) ? 2
              : !strcmp(l, "anon_inode:[eventfd]") ? 3 : 4;
    }
    closedir(d);
}

/* close_range over every file opening the device opened (made[], kinds as
 * fd_kinds; lo and hi set). */
static void bulk_close(const char *made, int *lo, int *hi)
{
    *lo = *hi = -1;
    for (int fd = 0; fd < MAX_FDS; fd++)
        if (made[fd]) { if (*lo < 0) *lo = fd; *hi = fd; }
    if (*lo < 0 || syscall(SYS_close_range, *lo, *hi, 0)) exit(6);
}

/* f put at every number in want[] (1), then closed unless it is one. */
static int put_at(int f, const char *want)
{
    int n = 0;
    if (f < 0) exit(6);
    for (int fd = 0; fd < MAX_FDS; fd++)
        if (want[fd]) { if (fd != f && dup2(f, fd) != fd) exit(6); n++; }
    if (f >= MAX_FDS || !want[f]) close(f);
    return n;
}

static void open_at(int fd)
{
    char p[512];
    snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
    int f = open(p, O_RDWR);
    if (f < 0) exit(6);
    if (f != fd && (dup2(f, fd) != fd || close(f))) exit(6);
}

int main(int argc, char **argv)
{
    if (argc < 4) return 2;
    const char *c = argv[1];
    void *h = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!h) { puts(dlerror()); return 3; }
    void **(*list)(int *) = (void **(*)(int *))dlsym(h, "ibv_get_device_list");
    void *(*opendev)(void *) = (void *(*)(void *))dlsym(h, "ibv_open_device");
    int (*closedev)(void *) = (int (*)(void *))dlsym(h, "ibv_close_device");
    int (*fds)(int *, int) = (int (*)(int *, int))dlsym(h, "nvsnap_ibv_fds");
    if (!list || !opendev || !closedev || !fds) return 4;
    char before[MAX_FDS], made[MAX_FDS];
    /* As a seccomp profile does from the start (deniedcycle, deniedemfile). */
    if (!strcmp(c, "deniedcycle") || !strcmp(c, "deniedemfile") || !strncmp(c, "deniedswap", 10)) deny_kcmp();
    int base_fds = count_fds();  /* before any context (deniedcycle) */
    fd_kinds(before);
    int many = !strncmp(c, "many:", 5) ? atoi(c + 5) : 1;
    void **l = list(NULL), *ctx = NULL;
    for (int i = 0; i < many; i++)
        if (!l || !(ctx = opendev(l[0]))) return 5;
    fd_kinds(made);
    for (int fd = 0; fd < MAX_FDS; fd++) made[fd] = before[fd] ? 0 : made[fd];
    /* Loaded by the library's first call. */
    void *fk = dlopen(argv[3], RTLD_NOW | RTLD_NOLOAD);
    int (*live)(void) = fk ? (int (*)(void))dlsym(fk, "fake_open_contexts") : NULL;
    if (!live) return 4;
    int nccl = nccl_dev_fd(fds);
    /* kcmp denied from the start: the library lists nothing. */
    if (nccl < 0 && strcmp(c, "deniedcycle") && strcmp(c, "deniedemfile")) return 5;
    if (!strcmp(c, "lowstdio")) {
        /* "release", then the process closes 0, 1 and 2 (a daemonized
         * worker), then "load" opens NCCL's device again: the library's
         * copies of its files must not take those numbers. stdout is
         * closed: the copy's number comes back in the exit status. */
        int (*suspend)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_suspend");
        int (*restore)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_restore");
        char r[256];
        if (!suspend || !restore || suspend(r, sizeof(r))) return 5;
        close(0); close(1); close(2);
        if (restore(r, sizeof(r))) return 7;
        int v[MAX_FDS], k = fds(v, MAX_FDS), low = 0;
        for (int i = 1; i < k && i < MAX_FDS; i += 2) low |= v[i] < 3;  /* copies at odd places */
        return k < 2 ? 5 : low ? 40 : 0;
    }
    int sock = -1;  /* sockreuse, pinsock: the app's socket */
    if (!strcmp(c, "peer")) {
        /* Another process's NCCL, through its own copy of the library:
         * sends its device file and the library's copy of it (one open
         * file) to PEER_FD, then waits for a byte back. */
        int s = atoi(getenv("PEER_FD")), v[MAX_FDS], k = fds(v, MAX_FDS);
        char b = 0, cm[CMSG_SPACE(2 * sizeof(int))] = { 0 };
        struct iovec io = { &b, 1 };
        struct msghdr m = { .msg_iov = &io, .msg_iovlen = 1, .msg_control = cm, .msg_controllen = sizeof(cm) };
        struct cmsghdr *h = CMSG_FIRSTHDR(&m);
        if (k < 2) return 5;
        h->cmsg_level = SOL_SOCKET, h->cmsg_type = SCM_RIGHTS, h->cmsg_len = CMSG_LEN(2 * sizeof(int));
        memcpy(CMSG_DATA(h), v, 2 * sizeof(int));
        return sendmsg(s, &m, 0) == 1 && read(s, &b, 1) == 1 ? 0 : 6;
    }
    if (!strcmp(c, "scm") || !strcmp(c, "scmcloexec")) {
        /* NCCL's device file and the library's copy of it are freed by
         * close_range, and another process (its own library, the same
         * device) sends its device file and its copy (one open file) by
         * SCM_RIGHTS into those numbers: close-on-exec with "scmcloexec"
         * (MSG_CMSG_CLOEXEC). A mapping of NCCL's device stands for RDMA
         * that closing the numbers leaves. Prints whether quiesce and
         * "release" passed, whether the process is doomed, and how many
         * of the two received numbers are still open. */
        int cx = !strcmp(c, "scmcloexec"), pin = nth_dev_fd(fds, 1), sv[2], got[2];
        void *map = mmap(NULL, 4096, PROT_READ, MAP_SHARED, nccl, 0);
        if (pin < 0 || map == MAP_FAILED || socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) return 6;
        pid_t pid = fork();
        if (!pid) {
            char a[16];
            snprintf(a, sizeof(a), "%d", sv[1]);
            setenv("PEER_FD", a, 1);
            execv(argv[0], (char *[]){ argv[0], "peer", argv[2], argv[3], NULL });
            _exit(9);
        }
        close(sv[1]);
        if (pid < 0 || syscall(SYS_close_range, nccl, nccl, 0) || syscall(SYS_close_range, pin, pin, 0)) return 6;
        char b, cm[CMSG_SPACE(2 * sizeof(int))];
        struct iovec io = { &b, 1 };
        struct msghdr m = { .msg_iov = &io, .msg_iovlen = 1, .msg_control = cm, .msg_controllen = sizeof(cm) };
        if (recvmsg(sv[0], &m, cx ? MSG_CMSG_CLOEXEC : 0) != 1 || !CMSG_FIRSTHDR(&m)) return 6;
        memcpy(got, CMSG_DATA(CMSG_FIRSTHDR(&m)), sizeof(got));
        int at[2] = { nccl, pin };
        for (int i = 0; i < 2; i++)
            if (got[i] != at[i] && (dup3(got[i], at[i], cx ? O_CLOEXEC : 0) != at[i] || close(got[i]))) return 6;
        char rep[GPUSHARE_REPLY_MAX];
        do_quiesce(rep, sizeof(rep));
        int qok = !strcmp(rep, "ok quiesced"), rok = -1;
        if (qok) do_release(rep, sizeof(rep), NULL), rok = !strncmp(rep, "ok", 2);
        printf("quiesce_ok=%d release_ok=%d doomed=%d received_live=%d\n", qok, rok, ibv_doomed_here,
               (fcntl(nccl, F_GETFD) >= 0) + (fcntl(pin, F_GETFD) >= 0));
        if (write(sv[0], "x", 1) != 1 || waitpid(pid, NULL, 0) != pid) return 6;
        return 0;
    }
    if (!strcmp(c, "deniedemfile")) {
        /* kcmp denied from the start, and the fd table full when NCCL
         * closes its device: no file of the library's may be left. */
        int fill[16], nf = fill_fds(fill, 16);
        int r = closedev(ctx);
        for (int i = 0; i < nf; i++) close(fill[i]);
        printf("close_ok=%d leaked=%d rdma_open=%d\n", !r, count_fds() - base_fds, rdma_open());
        return 0;
    }
    if (!strcmp(c, "taint")) {
        /* The app's dup of NCCL's file takes the number of the library's
         * copy (dupat): unproven, left open. The app then closes its dup,
         * and NCCL opens its device again: every later check below. */
        int pin = nth_dev_fd(fds, 1);
        if (pin < 0) return 5;
        close(pin);
        if (dup(nccl) != pin || closedev(ctx) || close(pin) || !(ctx = opendev(l[0]))) return 5;
    } else if (!strcmp(c, "deniedswappipe") || !strcmp(c, "deniedswapepoll")) {
        /* kcmp denied from the start, so NCCL's numbers are taken by
         * number (as main). The app puts a file of another type at one of
         * them behind the library: a pipe at NCCL's device file's number,
         * or an epoll at its event file's (the second number listed). The
         * library's fence and "release" must refuse, and leave it open. */
        int (*fence)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_fence");
        int (*suspend)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_suspend");
        int v[MAX_FDS], k = fds(v, MAX_FDS), at, pf[2], f;
        char r[512];
        if (!fence || !suspend || k != 2 || v[0] != nccl) return 5;
        at = c[10] == 'p' ? v[0] : v[1];
        close(at);  /* behind the library's back */
        if (c[10] == 'p') {
            if (pipe(pf)) return 6;
            f = pf[0];
            close(pf[1]);
        } else if ((f = epoll_create1(0)) < 0) return 6;
        if (f != at && (dup2(f, at) != at || close(f))) return 6;
        int fo = fence(r, sizeof(r)) == 0;
        printf("fence_ok=%d fence_named=%d ", fo, !!strstr(r, "not NCCL's file any more"));
        int so = suspend(r, sizeof(r)) == 0;
        printf("suspend_ok=%d app_file_live=%d\n", so, fcntl(at, F_GETFD) >= 0);
        return 0;
    } else if (!strcmp(c, "reuse")) {
        close(nccl);  /* behind the library's back */
        open_at(nccl);
    } else if (!strcmp(c, "closed")) {
        closedev(ctx);
        open_at(nccl);
    } else if (!strcmp(c, "dup")) {
        if (dup(nccl) < 0) return 6;
    } else if (!strcmp(c, "sockreuse") || !strcmp(c, "pinsock")) {
        sock = c[0] == 's' ? nccl : nth_dev_fd(fds, 1);
        if (sock < 0) return 5;
        close(sock);  /* behind the library's back */
        sock_at(sock);
    } else if (!strcmp(c, "sockets")) {
        /* close_range over everything opening the device opened; the app
         * then puts a live socket at every one of those numbers but its
         * device's own two (rdma-core closes those) and its wake eventfd;
         * then closes the device, as NCCL does. */
        int lo, hi, sv[2], nccl_ev = -1;
        char want[MAX_FDS];
        for (int fd = 0; fd < MAX_FDS && nccl_ev < 0; fd++) if (made[fd] == 2) nccl_ev = fd;
        for (int fd = 0; fd < MAX_FDS; fd++) want[fd] = made[fd] && made[fd] != 3 && fd != nccl && fd != nccl_ev;
        bulk_close(made, &lo, &hi);
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) return 6;
        int n = put_at(sv[0], want), live = 0;
        close(sv[1]);
        closedev(ctx);
        for (int fd = 0; fd < MAX_FDS; fd++) live += want[fd] && sock_live(fd);
        printf("sockets=%d sockets_live=%d\n", n, live);
        return 0;
    } else if (!strcmp(c, "reopencloexec")) {
        /* The app closes the library's copy of NCCL's device file and opens
         * the same device again, close-on-exec, at that number: the same
         * st_dev, st_ino, type and st_rdev, the flag set, but not the
         * library's open file (no mark). NCCL then closes its device. */
        int pin = nth_dev_fd(fds, 1);
        char p[512];
        snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
        if (pin < 0) return 5;
        close(pin);
        int f = open(p, O_RDWR | O_CLOEXEC);
        if (f < 0 || (f != pin && (dup3(f, pin, O_CLOEXEC) != pin || close(f)))) return 6;
        closedev(ctx);
        printf("app_file_live=%d\n", fcntl(pin, F_GETFD) >= 0);
        return 0;
    } else if (!strcmp(c, "deniedpin")) {
        /* kcmp denied; the app closes the library's copy of NCCL's device
         * file behind it and opens the same device again, getting the
         * copy's number back. NCCL then closes its device: the app's file
         * at that number must stay open. */
        int pin = nth_dev_fd(fds, 1);
        if (pin < 0) return 5;
        close(pin);
        open_at(pin);
        deny_kcmp();
        closedev(ctx);
        char p[64], l[512], want[512];
        snprintf(p, sizeof(p), "/proc/self/fd/%d", pin);
        snprintf(want, sizeof(want), "%s/uverbs0", getenv("IBDIR"));
        ssize_t k = readlink(p, l, sizeof(l) - 1);
        printf("app_file_live=%d\n", k > 0 && (l[k] = 0, !strcmp(l, want)));
        return 0;
    } else if (!strcmp(c, "emfileclose") || !strcmp(c, "emfilerelease")) {
        /* The fd table is full when NCCL closes its device, or between
         * quiesce and "release" (kcmp allowed): the library's copies must
         * still close, and "release" must not doom the process. */
        int (*fence)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_fence");
        int (*suspend)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_suspend");
        int (*doomed)(void) = (int (*)(void))dlsym(h, "nvsnap_ibv_doomed");
        char r[256];
        int fill[16], fo = c[5] == 'r' ? fence && fence(r, sizeof(r)) == 0 : 1;
        if (!suspend || !doomed) return 4;
        int nf = fill_fds(fill, 16), so = 1;
        if (c[5] == 'r') so = suspend(r, sizeof(r)) == 0;
        else closedev(ctx);
        for (int i = 0; i < nf; i++) close(fill[i]);
        printf("fence_ok=%d suspend_ok=%d doomed=%d rdma_left=%d devices_open=%d\n", fo, so, doomed(), rdma_open(),
               live());
        return 0;
    } else if (!strcmp(c, "dupat")) {
        /* The app closes the library's copy of NCCL's device file, then
         * dups NCCL's file for its own use: the dup lands at the copy's
         * number, the same open file. NCCL then closes its device. */
        int pin = nth_dev_fd(fds, 1);
        if (pin < 0) return 5;
        close(pin);
        int mine = dup(nccl);
        if (mine != pin) return 5;
        closedev(ctx);
        printf("app_dup_live=%d\n", fcntl(mine, F_GETFD) >= 0);
        return 0;
    } else if (!strcmp(c, "deniedcycle")) {
        /* kcmp denied; NCCL opens and closes its device ten times, nothing
         * reused behind the library: no file may be left behind. */
        deny_kcmp();
        if (closedev(ctx)) return 5;
        for (int i = 0; i < 10; i++)
            if (!(ctx = opendev(l[0])) || closedev(ctx)) return 5;
        char rep[GPUSHARE_REPLY_MAX];
        do_quiesce(rep, sizeof(rep));
        printf("leaked=%d devices_open=%d rdma_open=%d quiesce_rdma=%d\n", count_fds() - base_fds, live(),
               rdma_open(), !!strstr(rep, "outside NCCL's verbs library"));
        return 0;
    } else if (!strcmp(c, "epollpin")) {
        /* NCCL's event file is closed behind the library and its number
         * reused for the app's socket; the library's copy of it, for the
         * app's epoll (an anonymous inode, as the event file is). NCCL
         * then closes its device: the epoll must stay open. */
        int v[MAX_FDS], k = fds(v, MAX_FDS);
        if (k < 4) return 5;
        int ev = v[2], evpin = v[3], ep = epoll_create1(0), efd = eventfd(0, EFD_CLOEXEC);
        struct epoll_event e = { .events = EPOLLIN, .data.u64 = 0x5eed };
        if (ep < 0 || efd < 0 || epoll_ctl(ep, EPOLL_CTL_ADD, efd, &e)) return 6;
        close(ev);
        sock_at(ev);
        close(evpin);
        if (dup2(ep, evpin) != evpin) return 6;
        close(ep);
        closedev(ctx);
        char p[64], lk[512];
        snprintf(p, sizeof(p), "/proc/self/fd/%d", evpin);
        ssize_t n = readlink(p, lk, sizeof(lk) - 1);
        uint64_t one = 1;
        struct epoll_event got = { 0 };
        int delivered = write(efd, &one, sizeof(one)) == sizeof(one) && epoll_wait(evpin, &got, 1, 1000) == 1 &&
                        got.data.u64 == 0x5eed;
        printf("epoll_live=%d epoll_delivers=%d\n", n > 0 && (lk[n] = 0, !strcmp(lk, "anon_inode:[eventpoll]")),
               delivered);
        return 0;
    } else if (!strcmp(c, "epolltwin")) {
        /* NCCL's event file and the library's copy of it both closed
         * behind the library, each number reused for a close-on-exec dup
         * of one app epoll (one open file: kcmp matches the two, and every
         * anonymous inode has one st_dev/st_ino). "release" must not close
         * them: the epoll still delivers an eventfd's wakeup. */
        int v[MAX_FDS], k = fds(v, MAX_FDS);
        if (k < 4) return 5;
        int ev = v[2], evpin = v[3], ep = epoll_create1(0), efd = eventfd(0, EFD_CLOEXEC);
        struct epoll_event e = { .events = EPOLLIN, .data.u64 = 0x5eed };
        if (ep < 0 || efd < 0 || epoll_ctl(ep, EPOLL_CTL_ADD, efd, &e)) return 6;
        close(ev);
        close(evpin);
        if (dup3(ep, ev, O_CLOEXEC) != ev || dup3(ep, evpin, O_CLOEXEC) != evpin) return 6;
        close(ep);
        int (*suspend)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_suspend");
        char r[256] = "";
        int ok = suspend && suspend(r, sizeof(r)) == 0;
        uint64_t one = 1;
        struct epoll_event got = { 0 };
        int delivered = write(efd, &one, sizeof(one)) == sizeof(one) && epoll_wait(evpin, &got, 1, 1000) == 1 &&
                        got.data.u64 == 0x5eed;
        /* Both numbers still the app's one epoll (kcmp: the same file). */
        pid_t me = getpid();
        char pth[64], lk[512];
        snprintf(pth, sizeof(pth), "/proc/self/fd/%d", ev);
        ssize_t ln = readlink(pth, lk, sizeof(lk) - 1);
        int both = ln > 0 && (lk[ln] = 0, !strcmp(lk, "anon_inode:[eventpoll]")) &&
                   syscall(SYS_kcmp, me, me, KCMP_FILE, ev, evpin) == 0;
        printf("suspend_ok=%d epoll_delivers=%d both_epoll=%d\n", ok, delivered, both);
        return 0;
    } else if (!strcmp(c, "bothsock")) {
        /* NCCL's device file and the library's copy of it both closed
         * behind the library, each number reused for the app's socket. */
        int pin = nth_dev_fd(fds, 1);
        if (pin < 0) return 5;
        sock = nccl;
        close(nccl);
        close(pin);
        sock_at(nccl);
        sock_at(pin);
    } else if (!strcmp(c, "denied")) {
        deny_kcmp();
    } else if (!strcmp(c, "suspend")) {
        /* "release": every file of NCCL's device closes, copies too. */
        int (*suspend)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_suspend");
        char r[256];
        int ok = suspend && suspend(r, sizeof(r)) == 0;
        printf("suspend_ok=%d left_open=%d devices_open=%d\n", ok, rdma_open(), live());
        return 0;
    }
    /* Without Python, mx-pause is the pause's RDMA check alone: "ok no
     * Python; N RDMA device file(s) open, M mapped", or "err N RDMA device
     * file(s) still open, M mapped (...)". */
    char rep[GPUSHARE_REPLY_MAX];
    do_py(rep, sizeof(rep), mx_py, sizeof(mx_py), "mx", "pause", "");
    int o = -1, m = -1;
    const char *s = strstr(rep, "; ");
    if (!strncmp(rep, "ok", 2) ? !s || sscanf(s, "; %d RDMA device file(s) open, %d mapped", &o, &m) != 2
                               : sscanf(rep, "err %d RDMA device file(s) still open, %d mapped", &o, &m) != 2)
        fprintf(stderr, "mx-pause: %s\n", rep);
    printf("pause_open=%d pause_mapped=%d mx_pause_ok=%d mx_named=%d\n", o, m, !strncmp(rep, "ok", 2),
           !!strstr(rep, FD_IDENTITY_TEXT));
    do_quiesce(rep, sizeof(rep));
    printf("quiesce_ok=%d quiesce_rdma=%d quiesce_named=%d\n", !strcmp(rep, "ok quiesced"),
           !!strstr(rep, "outside NCCL's verbs library"), !!strstr(rep, FD_IDENTITY_TEXT));
    printf("devices_open=%d", live());
    if (!strcmp(c, "reuse") || sock >= 0) {
        /* "release" itself, past the checks: it must not close the app's
         * file either (rdma-core closes the numbers). */
        int (*suspend)(char *, size_t) = (int (*)(char *, size_t))dlsym(h, "nvsnap_ibv_suspend");
        int ok = suspend && suspend(rep, sizeof(rep)) == 0;
        printf(" suspend_ok=%d suspend_reused=%d devices_after=%d", ok, !!strstr(rep, "not NCCL's file any more"),
               live());
        if (sock >= 0) printf(" sock_live=%d", sock_live(sock));
        int (*doomed)(void) = (int (*)(void))dlsym(h, "nvsnap_ibv_doomed");
        printf(" doomed=%d", doomed ? doomed() : -1);
    }
    printf("\n");
    return 0;
}
"""

# nixl-pause's worker (test_nixl_host.py) runs this once libnvsnap_ibv is
# loaded: NCCL's device, opened through it, and, with REUSE, its file closed behind the library and the number
# reused by another verbs file.
NIXL_PRE = r"""
lib = ctypes.CDLL(os.environ["SHIM"], mode=os.RTLD_NOLOAD)
lib.ibv_get_device_list.restype = ctypes.POINTER(ctypes.c_void_p)
lib.ibv_open_device.restype = ctypes.c_void_p
lib.ibv_open_device.argtypes = [ctypes.c_void_p]
for _ in range(int(os.environ.get("MANY", "1"))):
    ctx = lib.ibv_open_device(lib.ibv_get_device_list(None)[0])
    assert ctx
dev = os.path.join(os.environ["IBDIR"], "uverbs0")
a = (ctypes.c_int * 128)()
k = lib.nvsnap_ibv_fds(a, 128)
nccl = [f for f in a[:k] if os.readlink("/proc/self/fd/%d" % f) == dev][0]
if os.environ.get("TAINT"):  # the app's dup at the library's copy (unproven), then NCCL reopens
    pin = [f for f in a[:k] if os.readlink("/proc/self/fd/%d" % f) == dev][1]
    os.close(pin)
    os.dup2(nccl, pin)  # inheritable, as C's dup: not close-on-exec
    lib.ibv_close_device.argtypes = [ctypes.c_void_p]
    assert lib.ibv_close_device(ctypes.c_void_p(ctx)) == 0
    os.close(pin)
    assert lib.ibv_open_device(lib.ibv_get_device_list(None)[0])
if os.environ.get("REUSE"):
    os.close(nccl)
    f = os.open(dev, os.O_RDWR)
    if f != nccl:
        os.dup2(f, nccl)
        os.close(f)
"""


class RdmaFdReuse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(IBV_INC, "infiniband/verbs.h")) or \
                not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc, infiniband/verbs.h (IBV_INC) and cuda.h (CUDA_INC)")
        cls.tmp = t = tempfile.mkdtemp()
        cls.ib = os.path.join(t, "ib")
        os.mkdir(cls.ib)
        with open(os.path.join(cls.ib, "uverbs0"), "wb") as f:
            f.write(b"\0" * 4096)
        os.mkdir(os.path.join(t, "fake"))
        cls.fake = os.path.join(t, "fake", "libibverbs.so.1")
        cls.shim = os.path.join(t, "libnvsnap_ibv.so")
        for name, text in (("fake.c", FAKE), ("fake.map", FAKE_MAP), ("stub.c", STUB), ("probe.c", PROBE)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)

        def cc(*args):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", IBV_INC, "-I", SRC, "-I", CUDA_INC,
                            *rdma_defines(cls.ib), *args], check=True)
        subprocess.run(["gcc", "-shared", "-fPIC", "-I", IBV_INC,
                        "-Wl,--version-script=" + os.path.join(t, "fake.map"), "-o", cls.fake,
                        os.path.join(t, "fake.c")], check=True)
        cc("-fPIC", "-shared", "-fvisibility=hidden", "-Wl,-soname,libnvsnap_ibv.so",
           "-Wl,--version-script=" + os.path.join(SRC, "nvsnap_ibv.map"), "-o", cls.shim,
           os.path.join(SRC, "nvsnap_ibv.c"), "-ldl", "-lpthread")
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c"))
        cc("-fpatchable-function-entry=4", "-shared", "-fPIC", "-o", os.path.join(t, "libnvsnap_gpushare.so"),
           os.path.join(SRC, "gpushare.c"), "-ldl", "-lpthread")
        cc("-o", os.path.join(t, "nvsnap-gpu-suspend"), os.path.join(SRC, "nvsnap-gpu-suspend.c"), "-ldl", "-lpthread")
        cc("-Wno-unused-function", "-o", os.path.join(t, "probe"), os.path.join(t, "probe.c"),
           os.path.join(t, "libcuda.so.1"), "-Wl,-rpath," + t, "-ldl", "-lpthread")
        cls.env = dict(os.environ, LD_LIBRARY_PATH=t, IBDIR=cls.ib, NVSNAP_IBV_REAL_LIB=cls.fake,
                       FAKE_UVERBS=os.path.join(cls.ib, "uverbs0"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, case):
        p = subprocess.run([os.path.join(self.tmp, "probe"), case, self.shim, self.fake],
                           capture_output=True, text=True, timeout=60, env=self.env)
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return dict(kv.split("=", 1) for kv in p.stdout.split())

    def test_nccls_files_alone_pass(self):
        out = self.probe("owned")
        self.assertEqual((out["pause_open"], out["pause_mapped"]), ("0", "0"), out)
        self.assertEqual((out["mx_pause_ok"], out["quiesce_ok"]), ("1", "1"), out)

    def test_release_closes_every_file_of_nccls_device(self):
        out = self.probe("suspend")
        self.assertEqual((out["suspend_ok"], out["left_open"], out["devices_open"]), ("1", "0", "0"),
                         "RDMA files left after the release: %s" % out)

    def test_kcmp_denied_refuses_named_before_release(self):
        # A seccomp profile that denies kcmp: NCCL's files cannot be told
        # from another's at the same number. mx-pause refuses before it
        # pauses anything, quiesce refuses, both with the named reason the
        # agent classes (metrics.FDIdentityText); NCCL's device stays open.
        out = self.probe("denied")
        self.assertEqual((out["mx_pause_ok"], out["mx_named"]), ("0", "1"), out)
        self.assertEqual((out["quiesce_ok"], out["quiesce_named"]), ("0", "1"), out)
        self.assertEqual(out["devices_open"], "1", "something was released: %s" % out)

    def test_reused_number_counts_and_refuses_before_release(self):
        out = self.probe("reuse")
        self.assertGreaterEqual(int(out["pause_open"]), 1,
                                "another verbs file at NCCL's old number was taken for NCCL's: %s" % out)
        self.assertEqual(out["mx_pause_ok"], "0", "mx-pause passed with another verbs file open: %s" % out)
        self.assertEqual((out["quiesce_ok"], out["quiesce_rdma"]), ("0", "1"),
                         "quiesce did not refuse on the RDMA file: %s" % out)
        self.assertEqual(out["devices_open"], "1", "something was released: %s" % out)
        # "release" past the checks refuses too, before closing anything.
        self.assertEqual((out["suspend_ok"], out["suspend_reused"], out["devices_after"]), ("0", "1", "1"), out)

    def test_number_reused_after_the_library_closed_it_counts(self):
        out = self.probe("closed")
        self.assertEqual((out["pause_open"], out["mx_pause_ok"], out["quiesce_ok"]), ("1", "0", "0"), out)

    def test_socket_at_nccls_number_refuses_and_stays_open(self):
        # The app closes NCCL's device file behind the library and gets the
        # number back for a socket. The checks count NCCL's file (the
        # library's copy), and "release" refuses before rdma-core closes
        # the number: the app's socket stays open.
        out = self.probe("sockreuse")
        self.assertEqual((out["mx_pause_ok"], out["quiesce_ok"], out["devices_open"]), ("0", "0", "1"), out)
        self.assertEqual((out["suspend_ok"], out["suspend_reused"], out["devices_after"]), ("0", "1", "1"), out)
        self.assertEqual(out["sock_live"], "1", "release closed the app's socket: %s" % out)

    def test_socket_at_the_librarys_copy_refuses_and_stays_open(self):
        # The same at the number of the library's copy of NCCL's file:
        # the copy is not the library's any more, so NCCL's file cannot be
        # told; everything refuses, and nothing closes the app's socket.
        out = self.probe("pinsock")
        self.assertEqual((out["mx_pause_ok"], out["quiesce_ok"], out["devices_open"]), ("0", "0", "1"), out)
        self.assertEqual((out["suspend_ok"], out["suspend_reused"], out["devices_after"]), ("0", "1", "1"), out)
        self.assertEqual(out["sock_live"], "1", "release closed the app's socket: %s" % out)

    def test_kcmp_denied_number_of_another_file_type_refuses_and_stays_open(self):
        # External review (2026-12-14): with kcmp denied from the start,
        # NCCL's numbers are taken by number (main's behaviour), but a
        # number that now holds a file of another type (a pipe at the
        # device file's, an epoll at the event file's) is not NCCL's: the
        # library's fence and "release" refuse, and the app's file stays
        # open. A file of the same device and kind cannot be told (as
        # main): see GPUSHARE.md.
        for case in ("deniedswappipe", "deniedswapepoll"):
            with self.subTest(case=case):
                out = self.probe(case)
                self.assertEqual((out["fence_ok"], out["fence_named"]), ("0", "1"), out)
                self.assertEqual((out["suspend_ok"], out["app_file_live"]), ("0", "1"), out)

    def test_kcmp_denied_close_device_leaves_the_apps_reopened_file(self):
        # Hostile app: with kcmp denied, it closes the library's copy of
        # NCCL's device file and opens the same device at that number.
        # The inode matches and the open file cannot be told apart: before,
        # ibv_close_device took it for the library's copy and closed the
        # app's file (invariants 8, 9). Unproven is not ours: left open.
        out = self.probe("deniedpin")
        self.assertEqual(out["app_file_live"], "1", "ibv_close_device closed the app's file: %s" % out)

    def test_kcmp_denied_open_close_cycles_leave_no_file(self):
        # With kcmp denied (from the start, as a seccomp profile does),
        # every ibv_close_device left the library's two copies open
        # (unproven): ten cycles leaked 20 files and kept each device
        # context alive. No copy is made that kcmp cannot prove, so none
        # is left (invariants 7, 8).
        out = self.probe("deniedcycle")
        self.assertEqual((out["leaked"], out["devices_open"], out["rdma_open"]), ("0", "0", "0"),
                         "not back to the baseline fd count: %s" % out)
        self.assertEqual(out["quiesce_rdma"], "0", "quiesce counted foreign RDMA files: %s" % out)

    def test_full_fd_table_at_close_still_closes_the_copies(self):
        # With the fd table full, the copies are still proven (kcmp needs
        # no free fd) and closed, and the device context goes.
        out = self.probe("emfileclose")
        self.assertEqual((out["rdma_left"], out["devices_open"]), ("0", "0"), out)

    def test_full_fd_table_between_quiesce_and_release_does_not_doom(self):
        # The same between quiesce and "release": the release must neither
        # doom the process nor leave the copies open.
        out = self.probe("emfilerelease")
        self.assertEqual((out["fence_ok"], out["suspend_ok"], out["doomed"]), ("1", "1", "0"), out)
        self.assertEqual((out["rdma_left"], out["devices_open"]), ("0", "0"), out)

    def test_apps_dup_at_the_copys_number_is_never_closed(self):
        # Hostile app: it closes the library's copy and dups NCCL's file,
        # getting the copy's number: the same open file, so kcmp matches.
        # The copy was made close-on-exec and dup clears it:
        # before, ibv_close_device closed the app's fd (invariant 8).
        out = self.probe("dupat")
        self.assertEqual(out["app_dup_live"], "1", "ibv_close_device closed the app's dup: %s" % out)

    def test_apps_cloexec_reopen_at_the_copys_number_is_never_closed(self):
        # The app's own close-on-exec open of the same device at the copy's
        # number passes the record and the flag: only kcmp tells it is not
        # the library's open file (a check that trusted the record would
        # close it).
        out = self.probe("reopencloexec")
        self.assertEqual(out["app_file_live"], "1", "ibv_close_device closed the app's file: %s" % out)

    def test_epoll_at_the_event_files_copy_is_never_closed(self):
        # Hostile app: NCCL's event file is replaced by a socket and the
        # library's copy of it by an epoll. Both are anonymous inodes with
        # the same st_dev/st_ino, so the inode check passed and
        # ibv_close_device closed the app's epoll (invariants 8, 9).
        out = self.probe("epollpin")
        self.assertEqual((out["epoll_live"], out["epoll_delivers"]), ("1", "1"),
                         "ibv_close_device closed the app's epoll: %s" % out)

    def test_epoll_dups_at_the_event_file_and_its_copy_are_never_closed(self):
        # Review of #4188 (pass 17): NCCL's event file and the library's
        # copy of it both replaced by close-on-exec dups of one app epoll.
        # kcmp matches the two (one open file) and the inode matches (every
        # anonymous inode shares one): "release" closed both, and the
        # app's epoll lost its eventfd's wakeups (invariants 8, 9).
        out = self.probe("epolltwin")
        self.assertEqual((out["suspend_ok"], out["epoll_delivers"], out["both_epoll"]), ("0", "1", "1"),
                         "release closed the app's epoll: %s" % out)

    def test_sockets_at_both_numbers_refuse_at_quiesce_not_after_the_fence(self):
        # Hostile app: NCCL's device file and the library's copy of it are
        # both replaced by sockets before quiesce. Neither number is an
        # RDMA file, so the RDMA scan finds nothing; before, the fence
        # passed, "release" then refused on the numbers and held NCCL's
        # verbs calls for good (doomed). Quiesce refuses now, and the
        # refused release that follows lets the calls run (invariants 7, 11).
        out = self.probe("bothsock")
        self.assertEqual((out["quiesce_ok"], out["devices_open"]), ("0", "1"), out)
        self.assertEqual((out["suspend_ok"], out["suspend_reused"], out["devices_after"]), ("0", "1", "1"), out)
        self.assertEqual(out["doomed"], "0", "NCCL's verbs calls are held for good: %s" % out)
        self.assertEqual(out["sock_live"], "1", "release closed the app's socket: %s" % out)

    def test_copy_never_lands_on_stdio_numbers(self):
        # A process that closed 0, 1 and 2 before "load": the library's
        # copies of NCCL's files must not take one of them (the shim logs
        # to 2, and the app may dup2 onto them). Exit 40: one did.
        p = subprocess.run([os.path.join(self.tmp, "probe"), "lowstdio", self.shim, self.fake],
                           capture_output=True, text=True, timeout=60, env=self.env)
        self.assertEqual(p.returncode, 0, "exit %d (40: a copy on 0, 1 or 2)" % p.returncode)

    def test_close_device_never_closes_a_number_the_library_lost(self):
        # close_range, then the app's live sockets at the numbers the
        # library had: ibv_close_device must close none of them.
        out = self.probe("sockets")
        self.assertGreaterEqual(int(out["sockets"]), 1, out)
        self.assertEqual(out["sockets_live"], out["sockets"], "ibv_close_device closed the app's sockets: %s" % out)

    def test_nccl_list_holds_any_number_of_devices(self):
        # gpushare's list of NCCL's files was a fixed table of 64 entries
        # (16 devices): with 17 the checks counted every file and refused.
        # The list is as long as the library's (tenth-pass P2).
        for k in ("16", "17", "24"):
            out = self.probe("many:" + k)
            self.assertEqual((out["pause_open"], out["mx_pause_ok"], out["quiesce_ok"], out["devices_open"]),
                             ("0", "1", "1", k), out)

    def test_kcmp_denied_full_fd_table_at_close_leaks_nothing(self):
        # kcmp denied and the fd table full when NCCL closes its device:
        # the library's copies could be proven neither by their mark
        # (fdinfo needs a free fd) nor by kcmp, and both leaked
        # (tenth-pass P2). With kcmp denied no copy is made at all.
        out = self.probe("deniedemfile")
        self.assertEqual((out["close_ok"], out["leaked"], out["rdma_open"]), ("1", "0", "0"), out)

    def test_lost_proof_refuses_every_later_capture_named(self):
        # Once a copy could not be proven (the app's dup at its number),
        # proof is never regained: after the app closes its dup and NCCL
        # opens its device again, mx-pause and quiesce still refuse, named,
        # with nothing released. Before, both passed.
        out = self.probe("taint")
        self.assertEqual((out["mx_pause_ok"], out["mx_named"]), ("0", "1"), out)
        self.assertEqual((out["quiesce_ok"], out["quiesce_named"], out["devices_open"]), ("0", "1", "1"), out)

    def test_peer_files_received_into_nccls_numbers_refuse_and_stay_open(self):
        # close_range frees NCCL's device file and the library's copy, and
        # another process's NCCL file (one open file, sent with the peer
        # library's copy) arrives by SCM_RIGHTS at both numbers. Received
        # without MSG_CMSG_CLOEXEC, the copy's number is not close-on-exec:
        # quiesce refuses, and both received files stay open.
        out = self.probe("scm")
        self.assertEqual((out["quiesce_ok"], out["doomed"], out["received_live"]), ("0", "0", "2"), out)

    def test_known_limit_peer_files_received_cloexec(self):
        # KNOWN LIMIT (docs/design/GPUSHARE.md): this pins today's
        # behaviour, so that a fix shows up as a change here. The same, with
        # the files received MSG_CMSG_CLOEXEC: the number and the copy hold
        # one open file, close-on-exec, of NCCL's device, and nothing in the
        # process can tell it from NCCL's own. Quiesce passes and "release"
        # closes both received files. Its fence, after NCCL's verbs closed,
        # finds RDMA left (the mapping) and dooms the process instead of
        # letting it run on, or be dumped, with it. Before, "release"
        # passed and the process ran on.
        out = self.probe("scmcloexec")
        self.assertEqual((out["quiesce_ok"], out["release_ok"], out["doomed"]), ("1", "0", "1"), out)
        self.assertEqual(out["received_live"], "0", "the known limit changed: %s" % out)

    def test_another_file_on_nccls_file_counts(self):
        out = self.probe("dup")
        self.assertEqual((out["pause_open"], out["mx_pause_ok"], out["quiesce_ok"]), ("1", "0", "0"), out)

    def nixl_pause(self, **env):
        env = dict(self.env, LD_PRELOAD=os.path.join(self.tmp, "libnvsnap_gpushare.so"), SHIM=self.shim,
                   PRE=NIXL_PRE, **env)
        env.pop("VLLM_NIXL_SIDE_CHANNEL_HOST", None)
        log = os.path.join(self.tmp, "log.%s" % self._testMethodName)
        w = subprocess.Popen([sys.executable, "-I", "-c", NIXL_WORKER, log, "ok"], env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        self.addCleanup(w.stderr.close)
        self.addCleanup(w.stdout.close)
        self.addCleanup(w.wait)
        self.addCleanup(w.kill)
        line = w.stdout.readline().strip()
        if line != "ready":
            w.kill()
            self.fail("worker did not start: %r %s" % (line, w.stderr.read()))
        return subprocess.run([os.path.join(self.tmp, "nvsnap-gpu-suspend"), "nixl-pause", str(w.pid)],
                              env=self.env, capture_output=True, text=True, timeout=150)

    def test_nixl_pause_passes_with_nccls_files_alone(self):
        p = self.nixl_pause()
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("released on 1 worker(s)", p.stdout)

    def test_nixl_pause_passes_with_17_devices(self):
        # 17 of NCCL's devices: the worker's list held 64 entries, so
        # after the connector shut down every NCCL file counted, and the
        # engine came back under a new id (tenth-pass P2).
        p = self.nixl_pause(MANY="17")
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        self.assertIn("released on 1 worker(s)", p.stdout)

    def test_nixl_pause_after_lost_proof_refuses_before_shutdown(self):
        # NCCL's files cannot be listed once proof was lost: the pause
        # refuses, named, before the connector shuts down, so the engine
        # keeps its id. Before, it passed.
        p = self.nixl_pause(TAINT="1")
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertIn("fd-identity-unavailable", p.stdout + p.stderr)
        with open(os.path.join(self.tmp, "log." + self._testMethodName)) as f:
            log = f.read()
        self.assertNotIn("shutdown", log)
        self.assertEqual([x for x in log.split("\n") if x.startswith("worker ") and x != "worker e0"], [], log)

    def test_nixl_pause_refuses_a_reused_number(self):
        p = self.nixl_pause(REUSE="1")
        self.assertNotEqual(p.returncode, 0, p.stdout)
        self.assertIn("RDMA device files still open after the release", p.stdout + p.stderr)


if __name__ == "__main__":
    unittest.main(verbosity=2)
