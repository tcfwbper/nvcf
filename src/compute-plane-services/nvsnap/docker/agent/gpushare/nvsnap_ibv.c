/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * libnvsnap_ibv.so: NCCL's verbs, made checkpointable.
 *
 * NCCL keeps its RDMA devices open, with queue pairs, memory registrations
 * and completion queues, until the process exits, and CRIU cannot dump
 * any of them. NCCL loads its verbs from the library NCCL_IBVERBS_LIB
 * names; pointed at this one, it gets shadow objects whose fields it
 * reads (queue pair numbers, memory keys, port LID and GIDs) keep their
 * values for the life of the process, while the real objects underneath
 * are destroyed before a checkpoint and created again after the restore,
 * on whatever NICs the process then has. The keys and queue pair numbers
 * NCCL sent its peers stay valid: the library translates them, on every
 * post, to the real ones, which the processes of the job exchange when
 * they are restored (gpushare's "fabmap" / "remap" lists).
 *
 * Only NCCL loads this library (dlopen, local), so other users of verbs in
 * the process (UCX, NIXL) are untouched. gpushare drives it from its
 * control thread: nvsnap_ibv_suspend at "release", nvsnap_ibv_restore at
 * "load", nvsnap_ibv_map at "fabmap", nvsnap_ibv_connect at "remap" and
 * nvsnap_ibv_open at "resume".
 *
 * Handled: reliable-connected queue pairs, completion queues without a
 * completion channel, memory registered with ibv_reg_mr, ibv_reg_mr_iova2
 * or ibv_reg_dmabuf_mr (GPU memory through a CUDA dma-buf), RoCE and IB.
 * A shared receive queue, an address handle or another queue pair type, a
 * receive with more than RECV_SGE scatter entries, a queue pair with a
 * failed completion, or an async event NCCL does not acknowledge makes the
 * suspend refuse. A refusal at the fence ("quiesce"), or at a release with no
 * fence before it, lets the workload run on. One at a release after a fence
 * (every rank fenced, its peers may be releasing) keeps NCCL's calls held
 * for good, and the process must be replaced (nvsnap_ibv_doomed).
 */
#define _GNU_SOURCE
#include <ctype.h>
#include <cuda.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <limits.h>
#include <linux/kcmp.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/eventfd.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "nocancel.h"

#define V11 "IBVERBS_1.1"

/* Write a log line to stderr. A dead stderr (a pipe whose reader has gone)
 * must never end the process: the write raises SIGPIPE on this thread, and
 * its default action kills. SIGPIPE is blocked on this thread only, around
 * the write; the one the write raised is taken back with a zero-timeout
 * sigtimedwait, unless one was pending before (the application's, which
 * stays). The application's disposition, every other thread's mask, and
 * errno are left as they were. */
static void log_write(const char *b, size_t n)
{
    int e = errno;
    sigset_t pipe_sig, old, pend;
    sigemptyset(&pipe_sig);
    sigaddset(&pipe_sig, SIGPIPE);
    int masked = pthread_sigmask(SIG_BLOCK, &pipe_sig, &old) == 0;
    int had = !masked || sigpending(&pend) != 0 || sigismember(&pend, SIGPIPE);
    ssize_t w = write(2, b, n);
    if (w < 0 && errno == EPIPE && !had) {
        static const struct timespec now = { 0, 0 };
        while (sigtimedwait(&pipe_sig, NULL, &now) < 0 && errno == EINTR) {}
    }
    if (masked) pthread_sigmask(SIG_SETMASK, &old, NULL);
    errno = e;
}

/* 1 on the thread holding omu (the object lists' lock, below), from
 * omu_lock to omu_unlock_log. */
static __thread int omu_mine;

/* Lines logged while omu is held: queued here and written once omu is
 * released (omu_unlock_log), so a stalled stderr reader never stalls a
 * call holding omu (invariant 12), whatever the code that logs. Guarded
 * by omu. A line that does not fit is dropped and counted. */
static char logq_buf[4096];
static size_t logq_n;
static int logq_dropped;

/* Every log line of this library: written now, or, on the thread holding
 * omu, queued until it is released. */
static void logf_(const char *fmt, ...)
{
    char b[512];
    va_list ap;
    int e = errno;
    va_start(ap, fmt);
    int n = snprintf(b, sizeof(b), "[nvsnap-ibv %d] ", getpid());
    vsnprintf(b + n, sizeof(b) - n - 1, fmt, ap);
    va_end(ap);
    strcat(b, "\n");
    size_t k = strlen(b);
    if (!omu_mine) log_write(b, k);
    else if (logq_n + k > sizeof(logq_buf)) logq_dropped++;
    else memcpy(logq_buf + logq_n, b, k), logq_n += k;
    errno = e;
}

/* ── the real verbs ───────────────────────────────────────────────────── */

static void *real_lib;
static struct {
    struct ibv_device **(*get_device_list)(int *);
    void (*free_device_list)(struct ibv_device **);
    const char *(*get_device_name)(struct ibv_device *);
    struct ibv_context *(*open_device)(struct ibv_device *);
    int (*close_device)(struct ibv_context *);
    int (*get_async_event)(struct ibv_context *, struct ibv_async_event *);
    void (*ack_async_event)(struct ibv_async_event *);
    int (*query_device)(struct ibv_context *, struct ibv_device_attr *);
    int (*query_port)(struct ibv_context *, uint8_t, struct _compat_ibv_port_attr *);
    int (*query_gid)(struct ibv_context *, uint8_t, int, union ibv_gid *);
    int (*query_gid_ex)(struct ibv_context *, uint32_t, uint32_t, struct ibv_gid_entry *, uint32_t, size_t);
    int (*query_pkey)(struct ibv_context *, uint8_t, int, __be16 *);
    int (*query_qp)(struct ibv_qp *, struct ibv_qp_attr *, int, struct ibv_qp_init_attr *);
    struct ibv_pd *(*alloc_pd)(struct ibv_context *);
    int (*dealloc_pd)(struct ibv_pd *);
    struct ibv_mr *(*reg_mr)(struct ibv_pd *, void *, size_t, int);
    struct ibv_mr *(*reg_mr_iova2)(struct ibv_pd *, void *, size_t, uint64_t, unsigned);
    struct ibv_mr *(*reg_dmabuf_mr)(struct ibv_pd *, uint64_t, size_t, uint64_t, int, int);
    int (*dereg_mr)(struct ibv_mr *);
    struct ibv_cq *(*create_cq)(struct ibv_context *, int, void *, struct ibv_comp_channel *, int);
    int (*destroy_cq)(struct ibv_cq *);
    struct ibv_qp *(*create_qp)(struct ibv_pd *, struct ibv_qp_init_attr *);
    int (*modify_qp)(struct ibv_qp *, struct ibv_qp_attr *, int);
    int (*destroy_qp)(struct ibv_qp *);
    int (*fork_init)(void);
    const char *(*event_type_str)(enum ibv_event_type);
    int (*query_ece)(struct ibv_qp *, struct ibv_ece *);
    int (*set_ece)(struct ibv_qp *, struct ibv_ece *);
    int (*query_port_speed)(struct ibv_context *, uint8_t, uint64_t *);
} R;

static pthread_once_t load_once = PTHREAD_ONCE_INIT;

static void load_real(void)
{
    const char *p = getenv("NVSNAP_IBV_REAL_LIB");
    real_lib = dlopen(p && *p ? p : "libibverbs.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!real_lib) { logf_("cannot load the real verbs: %s", dlerror()); return; }
#define L(f, v) (*(void **)&R.f = dlvsym(real_lib, "ibv_" #f, v))
    L(get_device_list, V11); L(free_device_list, V11); L(get_device_name, V11);
    L(open_device, V11); L(close_device, V11); L(get_async_event, V11); L(ack_async_event, V11);
    L(query_device, V11); L(query_port, V11); L(query_gid, V11); L(query_pkey, V11);
    L(query_qp, V11); L(alloc_pd, V11); L(dealloc_pd, V11); L(reg_mr, V11);
    L(reg_mr_iova2, "IBVERBS_1.8"); L(reg_dmabuf_mr, "IBVERBS_1.12"); L(dereg_mr, V11);
    L(create_cq, V11); L(destroy_cq, V11); L(create_qp, V11); L(modify_qp, V11);
    L(destroy_qp, V11); L(fork_init, V11); L(event_type_str, V11);
    L(query_ece, "IBVERBS_1.10"); L(set_ece, "IBVERBS_1.10"); L(query_port_speed, "IBVERBS_1.16");
#undef L
    /* ibv_query_gid_ex is an inline over this one (rdma-core 32 and later). */
    *(void **)&R.query_gid_ex = dlvsym(real_lib, "_ibv_query_gid_ex", "IBVERBS_1.11");
}

static int real_ok(void)
{
    pthread_once(&load_once, load_real);
    return real_lib && R.open_device;
}

/* ibv_query_device, or ENOSYS where the library lacks it (real_ok checks
 * only ibv_open_device). */
static int query_dev(struct ibv_context *c, struct ibv_device_attr *a)
{
    return R.query_device ? R.query_device(c, a) : ENOSYS;
}

/* ── shadow objects ───────────────────────────────────────────────────── */

/* Each shadow starts with the struct NCCL sees. */
struct vctx;
/* One generation of a translation table: readers load the pointer once. */
struct u32tab { int cap, used; uint32_t *k, *v; };
struct u32map { struct u32tab *t; };
/* type: the entry's enum ibv_gid_type (IB, RoCE v1, RoCE v2) when NCCL read
 * it, -1 if the provider could not tell. */
/* stale: cur and cur_index are from before the last release; the restore
 * refreshes only the entries a queue pair uses, a connection made after it
 * the one it names (ibv_modify_qp). */
struct vgid { uint8_t port; int index; union ibv_gid old, cur; int cur_index; int type; int stale; };
struct vport { uint8_t port; uint16_t old_lid, cur_lid; int queried; uint8_t link_layer; /* when NCCL first read it */ };
struct vctx {
    struct ibv_context v;
    struct ibv_device dev;          /* a copy: NCCL reads its name */
    char cur[IBV_SYSFS_NAME_MAX];   /* the device real is (or was last) open on */
    char cap[IBV_SYSFS_NAME_MAX];   /* cur at the last release (see cap_devs) */
    int cap_nports;                 /* its port count at the last release, -1 unknown */
    __be64 guid;                    /* real's node GUID, read once when real was opened (read_guid) */
    int guid_err;                   /* 0, or the error of that read: the GUID is not known */
    struct ibv_context *real;
    unsigned gen;                   /* changes whenever real does */
    /* Copies (dup) of real's command and event files, held while real is
     * open: a number is NCCL's file only while kcmp says it is still the
     * open file these hold (nvsnap_ibv_fds). -1: none (see pin_files).
     * pin_st: the file each was when made. */
    int pin[2];
    struct stat pin_st[2];
    char pin_kind[2][64];  /* the anonymous-inode kind of each file ("anon_inode:[...]"), or "" */
    int wake;                       /* eventfd: wakes the async event wait */
    struct vgid *gids; int n_gids;
    struct vport *ports; int n_ports;
    /* The device's GIDs now, every entry of every port the provider
     * reports (dev_scan, for on_dev): read whole, valid while devg_gen ==
     * gen + 1 and devg_epoch == avoid_epoch; else not read. */
    union ibv_gid *devg; int n_devg; unsigned devg_gen, devg_epoch;
    /* Keys and queue pair numbers are unique on one device only. */
    struct u32map lkeys;    /* NCCL's lkey -> real lkey */
    struct u32map qpn_v;    /* real qpn -> NCCL's qpn */
    struct u32map qpn_slot; /* real qpn -> slot in qslots, which never move (read without a lock) */
};
struct vpd { struct ibv_pd v; struct vctx *c; struct ibv_pd *real; };
enum { MR_PLAIN, MR_IOVA2, MR_DMABUF };
struct vmr {
    struct ibv_mr v; struct vpd *pd; struct ibv_mr *real;
    int kind, access; uint64_t iova, dmabuf_off; size_t dmabuf_size;
};
struct vcq {
    struct ibv_cq v; struct vctx *c; struct ibv_cq *real; int comp_vector;
    struct ibv_wc *held; int n_held, cap_held;  /* completions polled at suspend, for NCCL */
    int held_end;  /* one past the last saved completion, fixed while callers can poll */
};
#define RECV_SGE 4  /* a receive with more makes the process uncheckpointable */
struct recv_rec { uint64_t wr_id, seq; int n; struct ibv_sge sg[RECV_SGE]; };
struct vqp {
    struct ibv_qp v; struct vpd *pd; struct ibv_qp *real;
    struct ibv_qp_init_attr init;
    struct ibv_qp_attr attr[3]; int mask[3];  /* INIT, RTR, RTS, as NCCL set them */
    struct ibv_ece ece; int has_ece;
    struct recv_rec *recvs; int n_recvs, cap_recvs;  /* posted, not completed, in posting order */
    uint64_t recv_seq;                              /* numbers the records, for a rejected post */
    pthread_mutex_t rmu;  /* the records; held across a receive post (recv_done) */
    int remote;                                     /* index into rports after connect */
    int markers;     /* fence writes posted and not completed yet (omu, or the gate closed) */
    int fence_wait;  /* the current fence waits for this one's markers */
    int failed;      /* a completion failed: which receives finished is unknown */
    int no_addr;     /* its port (at INIT), or at RTR its GID or LID, could not be read: not restorable */
    int path_moved;  /* an alternate path, or a port set after INIT: its port is not tracked (never cleared) */
    int slot;
    int fresh;  /* re-created by a restore: 1 needs RTR and RTS, 2 RTS */
    /* The peer "connect" moved it to RTR with in this restore, kept at RTS
     * too, until nvsnap_ibv_open lets NCCL's calls run: every connect
     * until then must find the same one in its exchange, and keep its keys. */
    struct { int set; uint32_t qpn; uint16_t lid; union ibv_gid gid; } rtr;
};

/* Append x: 0, or -1 if out of memory (arr and n unchanged). */
#define PUSHP(arr, n, x) ({ \
        void *t_ = realloc(arr, ((n) + 1) * sizeof(*(arr))); \
        if (t_) (arr) = t_, (arr)[(n)++] = (x); \
        t_ ? 0 : -1; \
    })

static pthread_mutex_t omu = PTHREAD_MUTEX_INITIALIZER;  /* object lists */

/* The restore's and the undo's name for logf_, which queues on the
 * thread holding omu. */
#define logq logf_

/* Every holder of omu takes it here and releases it with omu_unlock_log
 * (a host test checks the source holds no other lock or unlock of it). */
static void omu_lock(void)
{
    pthread_mutex_lock(&omu);
    omu_mine = 1;
}

/* Release omu, then write what was queued while it was held (copied
 * first: another holder of omu may queue more meanwhile). errno is kept:
 * callers release omu on their way out with the reason set. */
static void omu_unlock_log(void)
{
    char out[sizeof(logq_buf)];
    int e = errno;
    size_t k = logq_n;
    int dropped = logq_dropped;
    if (k) memcpy(out, logq_buf, k);
    logq_n = 0;
    logq_dropped = 0;
    omu_mine = 0;
    pthread_mutex_unlock(&omu);
    if (k) log_write(out, k);
    if (dropped) logf_("%d log line(s) dropped (logged while the object lock was held; no room)", dropped);
    errno = e;
}

static struct vctx **ctxs; static int n_ctxs;
static struct vpd **pds; static int n_pds;
static struct vmr **mrs; static int n_mrs;
static struct vcq **cqs; static int n_cqs;
static struct vqp **qps; static int n_qps;
static int unsupported;  /* an object this library cannot re-create */
/* Out of memory for this library's own records. It must never end the
 * process (do no harm): NCCL's call goes through, as it would without the
 * library, and the process cannot be checkpointed from then on (the
 * fence refuses: "not capturable: shim_oom"). A call that cannot work
 * without its record fails as the real verbs fail out of memory (NULL,
 * ENOMEM); a suspend, restore or connect step fails with a reply. */
static int oom;
static int mark_lost(void)
{
    int first = !__atomic_exchange_n(&oom, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&unsupported, 1, __ATOMIC_SEQ_CST);
    return first;
}

static void lost(const char *what)
{
    if (mark_lost())
        logf_("out of memory recording %s: NCCL goes on, but this process cannot be checkpointed", what);
}

/* A provider object the library made for itself (a number it could not
 * use) and could not destroy: no handle to it is kept, so no suspend can
 * destroy it, and its number stays taken on the device. The process is
 * not capturable from then on (the fence refuses); NCCL goes on. */
static void stranded(const char *what)
{
    logf_("a %s this library made and rejected could not be destroyed: this process cannot be checkpointed", what);
    __atomic_store_n(&unsupported, 1, __ATOMIC_SEQ_CST);
}

static void drop(void **arr, int *n, void *x)
{
    for (int i = 0; i < *n; i++)
        if (arr[i] == x) { arr[i] = arr[--*n]; return; }
}


/* kcmp in this process: 0 not tried yet, 1 it has worked, -1 denied
 * before it ever worked (a seccomp profile such as RuntimeDefault without
 * CAP_SYS_PTRACE). Denied from the start keeps main's behaviour (the inv9
 * decision): NCCL's numbers are taken by number, unproven
 * (fd-identity-unverified; see by_number). Denied after it worked, a
 * number stays unproven and counts. */
static int kcmp_state;

/* 1 when fd is still the file pin holds: the same open file, not only the
 * same number (closed behind the library and reused, it is another); 0
 * when not (or one is closed). A kcmp the process may not make (a seccomp
 * profile, say) proves nothing: -1, and said once. */
static int same_file(int fd, int pin)
{
    static int said;
    if (fd < 0 || pin < 0) return 0;
    pid_t me = getpid();
    long r = syscall(SYS_kcmp, me, me, KCMP_FILE, fd, pin);
    if (r >= 0 || errno == EBADF) {
        if (r >= 0) __atomic_store_n(&kcmp_state, 1, __ATOMIC_SEQ_CST);
        return r == 0;
    }
    int e = errno, zero = 0;
    if (e == EPERM || e == EACCES || e == ENOSYS)
        __atomic_compare_exchange_n(&kcmp_state, &zero, -1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    if (!__atomic_exchange_n(&said, 1, __ATOMIC_SEQ_CST)) {
        if (__atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST) == -1)
            logf_("fd-identity-unverified: kcmp: %s: NCCL's RDMA files are taken by their numbers, unproven, as "
                  "before the copies", strerror(e));
        else
            logf_("fd-identity-unavailable: kcmp: %s: NCCL's RDMA files cannot be told from another user's; "
                  "the capture checks count them", strerror(e));
    }
    return -1;
}

/* 1 when NCCL's number j of c is taken by number, as main did: kcmp was
 * denied from the start, so no copy was made to prove it by. The number
 * must still hold a file like the one opened there (pin_files recorded
 * it: st_dev, st_ino, type and st_rdev, so the same verbs device; and the
 * anonymous-inode kind of the event file): a file of another type or
 * device at the number (a pipe, an epoll, a socket) is not NCCL's.
 * Another open of the same device, or another event file, cannot be told
 * without kcmp (as on main). */
static int same_record(int fd, const struct stat *st);
static int same_kind(int fd, const char *k);
static int by_number(const struct vctx *c, int j)
{
    int fd = c->real ? (j ? c->real->async_fd : c->real->cmd_fd) : -1;
    return fd >= 0 && c->pin[j] < 0 && __atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST) == -1 &&
           same_record(fd, &c->pin_st[j]) && same_kind(fd, c->pin_kind[j]);
}

/* The anonymous-inode kind of fd ("anon_inode:[eventpoll]", say) in
 * k (n bytes), or "" when fd is not an anonymous inode; -1 when it cannot
 * be read. */
static int anon_kind(int fd, char *k, size_t n)
{
    char p[40], l[64];
    snprintf(p, sizeof(p), "/proc/self/fd/%d", fd);
    ssize_t r = fd < 0 ? -1 : readlink(p, l, sizeof(l) - 1);
    if (r < 0) return -1;
    l[r] = 0;
    snprintf(k, n, "%s", strncmp(l, "anon_inode:", 11) ? "" : l);
    return 0;
}

/* 1 when fd is an anonymous inode of kind k, or k is "" (a device file:
 * same_record's st_rdev tells it). Every epoll, eventfd, timerfd and
 * verbs event file shares one inode (st_dev, st_ino): an app's epoll at
 * both NCCL's event-file number and the library's copy (two dups of one
 * file, so kcmp matches) passes every other check. Its kind does not. */
static int same_kind(int fd, const char *k)
{
    char now[64];
    return !k[0] || (!anon_kind(fd, now, sizeof(now)) && !strcmp(now, k));
}

/* 1 when fd is the file st was: the same st_dev, st_ino, type and, for a
 * device, st_rdev. The event file is an anonymous inode every epoll,
 * eventfd and timerfd shares, so this alone never proves a copy ours. */
static int same_record(int fd, const struct stat *st)
{
    struct stat now;
    return fd >= 0 && !syscall(SYS_fstat, fd, &now) && now.st_dev == st->st_dev && now.st_ino == st->st_ino &&
           (now.st_mode & S_IFMT) == (st->st_mode & S_IFMT) && now.st_rdev == st->st_rdev;
}

/* A copy of NCCL's file this library could not prove its own once
 * (unpin_files), or one of NCCL's numbers found not NCCL's file
 * (foreign_files): from then on no capture of this process goes ahead
 * (foreign_files, nvsnap_ibv_fds), for its life. Proof once lost is never
 * regained: the app may hold a file the library took for its own. */
static int tainted;

/* Hold a copy of each file c->real has open (see vctx.pin), proven by kcmp
 * as it is made. Without one (EMFILE; or kcmp denied, when no copy is made
 * at all, so none can be left unproven and leak), that file is never
 * listed as NCCL's: the pauses and the quiesce count it, and refuse. */
static void pin_files(struct vctx *c)
{
    int fd[2] = { c->real->cmd_fd, c->real->async_fd };
    for (int j = 0; j < 2; j++) {
        struct stat st = { 0 };
        /* Never 0, 1 or 2: in a process that closed them, a copy there
         * would take the shim's log (stderr) and the app's dup2 onto them. */
        c->pin[j] = fd[j] < 0 ? -1 : fcntl(fd[j], F_DUPFD_CLOEXEC, 3);
        if (c->pin[j] >= 0 && (fstat(c->pin[j], &st) || same_file(fd[j], c->pin[j]) != 1 ||
                               anon_kind(c->pin[j], c->pin_kind[j], sizeof(c->pin_kind[j]))))
            close(c->pin[j]), c->pin[j] = -1;  /* just made: ours */
        if (fd[j] >= 0 && c->pin[j] < 0 && __atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST) != -1)
            logf_("%s: no proven copy of file %d (fd table full, or kcmp denied): the capture checks will count it",
                  c->dev.name, fd[j]);
        if (fd[j] >= 0 && c->pin[j] < 0 && anon_kind(fd[j], c->pin_kind[j], sizeof(c->pin_kind[j])))
            st = (struct stat){ 0 };  /* its kind cannot be read: by_number never takes it */
        c->pin_st[j] = st;
    }
}

/* 1 when fd is the open file c->pin[j] holds, by kcmp, not only the same
 * number or inode. */
static int same_open(struct vctx *c, int j, int fd)
{
    return same_record(fd, &c->pin_st[j]) && same_kind(fd, c->pin_kind[j]) && same_file(fd, c->pin[j]) == 1;
}

/* 1 while c->pin[j] is still the copy pin_files made and NCCL's number is
 * still the open file it holds (invariant 9): the app may have closed
 * either and got the number back for its own file (an epoll, another
 * open of the device, a dup). The copy is close-on-exec (dup and dup2
 * clear it, so the app's dup of NCCL's file at the copy's number is not
 * the copy), its record matches, and kcmp says NCCL's number is the same
 * open file. Unproven is not ours (invariant 8; the copy is left open). */
static int pin_ours(struct vctx *c, int j)
{
    int fd = c->real ? (j ? c->real->async_fd : c->real->cmd_fd) : -1;
    int fl = c->pin[j] < 0 ? -1 : (int)syscall(SYS_fcntl, c->pin[j], F_GETFD);
    return fl >= 0 && (fl & FD_CLOEXEC) && same_record(c->pin[j], &c->pin_st[j]) &&
           same_kind(c->pin[j], c->pin_kind[j]) && same_open(c, j, fd);
}

/* Before real's files are closed (pin_ours compares with them): the
 * copies go, so the device closes with them. A copy that is not ours any
 * more is forgotten, never closed (invariant 8): the number is the app's. */
static void unpin_files(struct vctx *c)
{
    for (int j = 0; j < 2; j++) {
        if (c->pin[j] < 0) continue;
        if (pin_ours(c, j)) close(c->pin[j]);
        else {
            __atomic_store_n(&tainted, 1, __ATOMIC_SEQ_CST);
            logf_("%s: file %d is not this library's copy of NCCL's file any more (closed and reused behind it), "
                  "or cannot be proven its copy (kcmp denied): left open; no capture of this process goes ahead",
                  c->dev.name, c->pin[j]);
        }
        c->pin[j] = -1;
    }
}

/* ── the data path gate ───────────────────────────────────────────────── */

/* suspended: the real objects are gone (or going), or a fence holds them
 * until release; every call that uses a real object waits while it is not
 * 0. It is one word of two bits, changed only atomically: G_HELD, and
 * G_DOOM (held for good, see doom()), which reopen() never clears: a doom
 * and an open racing each other always end held. Each such call
 * stays in (inflight) until its shadow is up to date, so a suspend that
 * has waited for inflight to reach 0 sees every object there is.
 * translated: the real keys and queue pair numbers differ from NCCL's.
 * released: the real objects are gone until a restore brings them back.
 * poisoned: a failed restore attempt could not destroy or close all it
 * created (undo_attempt); for good (see nvsnap_ibv_restore). */
static int suspended, translated, inflight, released, poisoned;
enum { G_HELD = 1, G_DOOM = 2 };
static pthread_mutex_t gmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gcv = PTHREAD_COND_INITIALIZER;

static void enter(void)
{
    for (;;) {
        __atomic_add_fetch(&inflight, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&suspended, __ATOMIC_SEQ_CST)) return;
        __atomic_sub_fetch(&inflight, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&gmu);
        while (__atomic_load_n(&suspended, __ATOMIC_SEQ_CST)) pthread_cond_wait(&gcv, &gmu);
        pthread_mutex_unlock(&gmu);
    }
}
static void leave(void) { __atomic_sub_fetch(&inflight, 1, __ATOMIC_SEQ_CST); }

/* ── key and queue pair number translation ────────────────────────────── */

static uint32_t hash32(uint32_t x) { x ^= x >> 16; x *= 0x7feb352d; x ^= x >> 15; x *= 0x846ca68b; return x ^ (x >> 16); }

/* Writers hold omu; readers on the data path take no lock. A table that
 * grows is a new generation (capacity and both arrays), published with one
 * pointer that a reader loads once; the old one is kept, never freed (they
 * are small: one entry per queue pair or registration), so a reader still
 * on it finishes there. Values are written before keys. */
static struct u32tab *tab_new(int cap)
{
    struct u32tab *t = calloc(1, sizeof(*t));
    if (!t || !(t->k = malloc(cap * 4)) || !(t->v = calloc(cap, 4))) {
        if (t) free(t->k), free(t);
        return NULL;
    }
    memset(t->k, 0xff, cap * 4);
    t->cap = cap;
    return t;
}

static void tab_put(struct u32tab *t, uint32_t k, uint32_t v)
{
    for (uint32_t i = hash32(k);; i++) {
        uint32_t s = i & (t->cap - 1);
        if (t->k[s] == 0xffffffff || t->k[s] == k) {
            if (t->k[s] == 0xffffffff) t->used++;
            __atomic_store_n(&t->v[s], v, __ATOMIC_SEQ_CST);
            __atomic_store_n(&t->k[s], k, __ATOMIC_SEQ_CST);
            return;
        }
    }
}

/* 0, or -1 if out of memory (the map unchanged). */
static int map_put(struct u32map *m, uint32_t k, uint32_t v)
{
    struct u32tab *t = m->t;
    if (!t || 2 * (t->used + 1) > t->cap) {
        struct u32tab *b = tab_new(t ? t->cap * 2 : 64);
        if (b) {
            for (int i = 0; t && i < t->cap; i++) if (t->k[i] != 0xffffffff) tab_put(b, t->k[i], t->v[i]);
            __atomic_store_n(&m->t, b, __ATOMIC_SEQ_CST);
            t = b;
        } else if (!t || t->used + 1 >= t->cap) {
            return -1;  /* tab_put needs a free slot to end its probe */
        }  /* else the old table, fuller than usual, takes it */
    }
    tab_put(t, k, v);
    return 0;
}

/* map_put for a map no reader can reach (a peer table being built while
 * NCCL's calls are held): the table it outgrows is freed, not kept. */
static int map_put_staged(struct u32map *m, uint32_t k, uint32_t v)
{
    struct u32tab *t = m->t;
    if (map_put(m, k, v)) return -1;
    if (t && m->t != t) free(t->k), free(t->v), free(t);
    return 0;
}

static void map_clear(struct u32map *m)
{
    if (m->t) memset(m->t->k, 0xff, m->t->cap * 4), m->t->used = 0;
}

static int map_get(const struct u32map *m, uint32_t k, uint32_t *v)
{
    const struct u32tab *t = __atomic_load_n(&m->t, __ATOMIC_SEQ_CST);
    if (!t) return -1;
    for (uint32_t i = hash32(k), n = 0; n < (uint32_t)t->cap; i++, n++) {
        uint32_t s = i & (t->cap - 1);
        uint32_t x = __atomic_load_n(&t->k[s], __ATOMIC_SEQ_CST);
        if (x == k) { *v = __atomic_load_n(&t->v[s], __ATOMIC_SEQ_CST); return 0; }
        if (x == 0xffffffff) return -1;
    }
    return -1;
}

/* A remote port, by the GID (and LID) its process had before the restore:
 * its new GID and LID, and its keys and queue pair numbers old -> new, as
 * the current restore's exchange gives them (port: it has the port row).
 * kcount: each sending process's count of its key rows (by its token);
 * nkeys: their sum (64 bits: the counts cannot wrap), the key rows the
 * exchange must hold; qsend: the tokens
 * of the processes that sent queue pair rows (each must send a count).
 * iqpns: old -> new of queue pairs captured before NCCL connected them
 * (ibvi rows), for connections NCCL makes after the restore only: a
 * reconnect never maps a peer to one (see map_gid). */
struct rport {
    union ibv_gid old, cur; uint16_t old_lid, cur_lid; struct u32map keys, qpns, iqpns; int port;
    struct u32map kcount, qsend; uint64_t nkeys; int counted;
};
static struct rport *rports; static int n_rports;
#define QCHUNK 1024
static struct vqp **qslots[64]; static int n_qslots;

static int qslot_add(struct vqp *q)
{
    if (n_qslots >= 64 * QCHUNK) return -1;
    if (!qslots[n_qslots / QCHUNK] && !(qslots[n_qslots / QCHUNK] = calloc(QCHUNK, sizeof(struct vqp *)))) {
        lost("queue pair slots");  /* as with no slot left: its receives are not tracked */
        return -1;
    }
    qslots[n_qslots / QCHUNK][n_qslots % QCHUNK] = q;
    return n_qslots++;
}


static int rport_find(const union ibv_gid *gid, int lid)
{
    for (int i = 0; i < n_rports; i++)
        if (gid ? !memcmp(rports[i].old.raw, gid->raw, 16) : rports[i].old_lid == lid) return i;
    return -1;
}

/* The remote port a connection's address names: by GID, or, with no GRH,
 * by LID. A port's rows share its LID, one set per GID its process showed,
 * and not every set has every queue pair (one that only a queue pair NCCL
 * had not connected used has its ibvi rows alone): by LID, the first set
 * with a port row whose queue pair rows (qpns; with iq, iqpns too) hold
 * qpn, else the first with the LID. */
static int rport_of(const struct ibv_ah_attr *ah, uint32_t qpn, int iq)
{
    if (ah->is_global) return rport_find(&ah->grh.dgid, 0);
    int first = -1;
    uint32_t x;
    for (int i = 0; i < n_rports; i++) {
        if (rports[i].old_lid != ah->dlid) continue;
        if (first < 0) first = i;
        if (rports[i].port && (!map_get(&rports[i].qpns, qpn, &x) || (iq && !map_get(&rports[i].iqpns, qpn, &x))))
            return i;
    }
    return first;
}

/* The numbers a peer translates when they come from this process's ports:
 * the old (visible) queue pair numbers and rkeys of every process on them,
 * from the last exchange (ibvq/ibvi/ibvk rows), and from earlier ones while
 * a peer may still translate them. A queue pair or registration made after
 * a restore keeps its real number as its visible one, so it must not get
 * one of these: a peer would map it to another object (the wrong queue
 * pair, the wrong buffer). Kept per GID the rows came under (old), with
 * every new GID a port row of a kept exchange gave it (cur: one per
 * exchange that mapped it elsewhere), and checked against the GIDs of the
 * device the new object is on when it is made (on_dev): a process may read
 * its GID only after the exchange (an in-place restore of one that had not
 * used it yet), or never read the port at all. avoid_epoch changes with
 * the sets. Read and written under omu. */
struct avoid_set { union ibv_gid old, *cur; int n_cur; struct u32map q, k; };
static struct avoid_set *avoid; static int n_avoid;
static unsigned avoid_epoch;

static int map_get(const struct u32map *m, uint32_t k, uint32_t *v);
static void map_free(struct u32map *m);

static int gid_zero(const union ibv_gid *g) { return !memcmp(g->raw, (uint8_t[16]){ 0 }, 16); }

/* Inside the gate (c->real stays), omu not held: the provider's calls
 * may wait, and NCCL's other threads and gpushare's control thread take
 * omu. Reads every GID of c's device into c->devg for on_dev, when there
 * are reservations and it is not read for this device and these sets: every
 * port the device reports (phys_port_cnt), every entry of each port's
 * table (gid_tbl_len), not only the ports NCCL has queried. A read that
 * fails part way is not kept (on_dev then cannot tell, see there). */
static void dev_scan(struct vctx *c)
{
    omu_lock();
    unsigned gen = c->gen, ep = avoid_epoch;
    int need = n_avoid && (c->devg_gen != gen + 1 || c->devg_epoch != ep);
    omu_unlock_log();
    if (!need) return;
    union ibv_gid *l = NULL;
    int nl = 0, ok = 0;
    struct ibv_device_attr da;
    memset(&da, 0, sizeof(da));
    if (c->real && !query_dev(c->real, &da) && da.phys_port_cnt) {
        ok = 1;
        for (int pt = 1; ok && pt <= da.phys_port_cnt; pt++) {
            struct ibv_port_attr pa;
            memset(&pa, 0, sizeof(pa));
            if (R.query_port(c->real, pt, (struct _compat_ibv_port_attr *)&pa) || pa.gid_tbl_len <= 0) ok = 0;
            for (int i = 0; ok && i < pa.gid_tbl_len; i++) {
                union ibv_gid x;
                if (R.query_gid(c->real, pt, i, &x)) { ok = 0; break; }
                if (gid_zero(&x)) continue;
                union ibv_gid *t = realloc(l, (nl + 1) * sizeof(*t));
                if (!t) { ok = 0; break; }
                l = t, l[nl++] = x;
            }
        }
    }
    omu_lock();
    if (ok && c->gen == gen && avoid_epoch == ep) {
        free(c->devg);
        c->devg = l, c->n_devg = nl, c->devg_gen = gen + 1, c->devg_epoch = ep;
        l = NULL;
    }
    omu_unlock_log();
    free(l);
    if (!ok) {
        static int said;
        if (!__atomic_exchange_n(&said, 1, __ATOMIC_SEQ_CST))
            logf_("%s: cannot read every GID of the device: numbers peers translate under any GID count as its own",
                  c->dev.name);
    }
}

/* omu held. Whether g is a GID of c's device: one NCCL read (old or now),
 * or one the provider lists now (dev_scan). When the device's GIDs are not
 * read whole for these reservations, which device g is on cannot be told:
 * it counts as c's, so a new object never takes a number a peer may
 * translate (it may take another try, see FRESH_TRIES). */
static int on_dev(struct vctx *c, const union ibv_gid *g)
{
    for (int i = 0; i < c->n_gids; i++)
        if (!memcmp(c->gids[i].old.raw, g->raw, 16) || !memcmp(c->gids[i].cur.raw, g->raw, 16)) return 1;
    if (c->devg_gen != c->gen + 1 || c->devg_epoch != avoid_epoch) return 1;
    for (int i = 0; i < c->n_devg; i++) if (!memcmp(c->devg[i].raw, g->raw, 16)) return 1;
    return 0;
}

/* omu held. Whether a number in a set's q or k (kind) is n, under a GID of
 * c's device: the set's old GID or any new GID it has had. */
static int avoid_hit(struct vctx *c, int kind, uint32_t n)
{
    uint32_t v;
    for (int i = 0; i < n_avoid; i++) {
        if (map_get(kind ? &avoid[i].k : &avoid[i].q, n, &v)) continue;
        if (on_dev(c, &avoid[i].old)) return 1;
        for (int j = 0; j < avoid[i].n_cur; j++) if (on_dev(c, &avoid[i].cur[j])) return 1;
    }
    return 0;
}

/* Numbers are unique per device, not per context: a process may open one
 * NIC more than once, and each context's objects share its numbers. */
static int same_dev(const struct vctx *a, const struct vctx *b)
{
    return a == b || !strcmp(a->dev.name, b->dev.name);
}

/* omu held. Whether n may not be the number of a new queue pair on c:
 * an old number peers translate, or the visible number of a live one on
 * its device (any context of it). */
static int qpn_taken(struct vctx *c, uint32_t n)
{
    if (avoid_hit(c, 0, n)) return 1;
    for (int i = 0; i < n_qps; i++) if (same_dev(qps[i]->pd->c, c) && qps[i]->v.qp_num == n) return 1;
    return 0;
}

/* omu held. The same for the rkey of a new registration on c. */
static int rkey_taken(struct vctx *c, uint32_t k)
{
    if (avoid_hit(c, 1, k)) return 1;
    for (int i = 0; i < n_mrs; i++) if (same_dev(mrs[i]->pd->c, c) && mrs[i]->v.rkey == k) return 1;
    return 0;
}

#define FRESH_TRIES 64

/* ── verbs NCCL calls ─────────────────────────────────────────────────── */

#define EXPORT __attribute__((visibility("default")))

EXPORT struct ibv_device **(ibv_get_device_list)(int *n)
{
    if (!real_ok()) { if (n) *n = 0; errno = ENOSYS; return NULL; }
    return R.get_device_list(n);
}
EXPORT void ibv_free_device_list(struct ibv_device **l) { R.free_device_list(l); }
EXPORT const char *ibv_get_device_name(struct ibv_device *d) { return R.get_device_name(d); }
EXPORT int ibv_fork_init(void) { return real_ok() ? R.fork_init() : ENOSYS; }
EXPORT const char *ibv_event_type_str(enum ibv_event_type e) { return real_ok() ? R.event_type_str(e) : "?"; }

static int w_poll_cq(struct ibv_cq *cq, int n, struct ibv_wc *wc);
static int w_req_notify_cq(struct ibv_cq *cq, int solicited) { (void)cq; (void)solicited; return EOPNOTSUPP; }
static int w_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad);
static int w_post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad);
static int w_post_srq_recv(struct ibv_srq *s, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad)
{ (void)s; (void)wr; *bad = wr; return EOPNOTSUPP; }

/* The node GUID of the device c->real holds, read once when it is opened
 * (by NCCL here, or by a restore attempt), so that the restore's duplicate
 * check makes no driver call. A read that fails, or a library without
 * ibv_query_device, leaves it unknown (guid_err), and that check refuses. */
static void read_guid(struct vctx *c)
{
    struct ibv_device_attr da;
    int e = query_dev(c->real, &da);
    c->guid = e ? 0 : da.node_guid;
    c->guid_err = e;
}

/* libnvsnap_gpushare keeps a reference to each verbs file of a context
 * NCCL opens, in a thread with its own fd table, so that quiesce can tell
 * the number from another file put at it (invariant 9). open 1 after the
 * context opens, 0 before it closes. Without the library: nothing. */
static void (*keeper_hook)(int, int);
static void find_keeper(void)
{
    *(void **)&keeper_hook = dlsym(RTLD_DEFAULT, "nvsnap_gpushare_rdma_fd");
}

static void keep_files(struct ibv_context *r, int open)
{
    static pthread_once_t once = PTHREAD_ONCE_INIT;
    if (!r) return;
    pthread_once(&once, find_keeper);
    if (!keeper_hook) return;
    keeper_hook(r->cmd_fd, open);
    keeper_hook(r->async_fd, open);
}

/* keep_files under omu (suspend, restore): the hook waits for the keeper
 * (up to 2 s) and may log, so it never runs under omu (invariant 12).
 * Queued here (omu), run by keep_files_run after omu is released, in the
 * same call, with the verbs gate still closed. A restore queues a device
 * only once it passed its checks (one that failed is closed, never queued).
 * A queue that could not grow is logged after omu too. */
struct kfile { struct ibv_context f; int open; };

/* The pins of c (its proven copies, vctx.pin), as a context for the
 * handover: listed as NCCL's (nvsnap_ibv_fds), they are told by the
 * keeper's references as NCCL's numbers are (rref_ok). */
static struct ibv_context pins_of(const struct vctx *c)
{
    struct ibv_context p = { .cmd_fd = c->pin[0], .async_fd = c->pin[1] };
    return p;
}
static struct kfile *kfq; static int n_kfq, kfq_lost;  /* omu */
static int keep_files_later(struct ibv_context *r, int open)
{
    struct kfile k = { .open = open };
    if (!r) return 0;
    k.f.cmd_fd = r->cmd_fd, k.f.async_fd = r->async_fd;
    if (!PUSHP(kfq, n_kfq, k)) return 0;
    kfq_lost = 1;
    return -1;
}
static void keep_files_run(void)
{
    omu_lock();
    struct kfile *q = kfq;
    int n = n_kfq, gone = kfq_lost;
    kfq = NULL, n_kfq = 0, kfq_lost = 0;
    omu_unlock_log();
    if (gone) lost("verbs files to hand over");
    /* One queue is one call's: the release queues only closes, the restore
     * only opens (once each device passed), so nothing in it cancels. */
    for (int i = 0; i < n; i++) keep_files(&q[i].f, q[i].open);
    free(q);
}

/* omu held: forget what this call queued (a restore that failed after
 * queueing; the undo closes those devices, so none is handed over). */
static void keep_files_drop(void)
{
    free(kfq);
    kfq = NULL, n_kfq = 0, kfq_lost = 0;
}

EXPORT struct ibv_context *ibv_open_device(struct ibv_device *dev)
{
    NOCANCEL;
    if (!real_ok()) { errno = ENOSYS; return NULL; }
    /* Without its wake, a suspend could not stop a thread waiting for its
     * async events before closing the real context. */
    int wake = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (wake < 0) return NULL;
    enter();
    struct ibv_context *r = R.open_device(dev);
    struct vctx *c = r ? calloc(1, sizeof(*c)) : NULL;
    if (!c) {
        int e = errno;
        if (r) R.close_device(r), e = ENOMEM;
        leave();
        close(wake);
        errno = e;
        return NULL;
    }
    c->real = r;
    keep_files(r, 1);
    c->dev = *dev;
    snprintf(c->cur, sizeof(c->cur), "%s", dev->name);
    read_guid(c);
    pin_files(c);
    struct ibv_context pc = pins_of(c);
    keep_files(&pc, 1);
    c->v.device = &c->dev;
    c->v.cmd_fd = -1;
    c->v.async_fd = -1;
    c->v.num_comp_vectors = r->num_comp_vectors;
    pthread_mutex_init(&c->v.mutex, NULL);
    c->v.ops.poll_cq = w_poll_cq;
    c->v.ops.req_notify_cq = w_req_notify_cq;
    c->v.ops.post_send = w_post_send;
    c->v.ops.post_recv = w_post_recv;
    c->v.ops.post_srq_recv = w_post_srq_recv;
    c->wake = wake;
    omu_lock();
    if (PUSHP(ctxs, n_ctxs, c)) lost("device contexts");
    omu_unlock_log();
    leave();
    return &c->v;
}

/* Objects are created and destroyed inside the gate, the registry update
 * included (see suspended). */
EXPORT int ibv_close_device(struct ibv_context *ctx)
{
    NOCANCEL;
    struct vctx *c = (struct vctx *)ctx;
    enter();
    omu_lock();
    drop((void **)ctxs, &n_ctxs, c);
    omu_unlock_log();
    struct ibv_context pc = pins_of(c);
    keep_files(&pc, 0);  /* before unpin_files closes them */
    unpin_files(c);
    /* Before the close: after it, another thread's context may get the
     * same numbers. A close that fails leaves the files open: handed over
     * again, so the keeper's references and the open files stay in step. */
    keep_files(c->real, 0);
    int r = c->real ? R.close_device(c->real) : 0;
    if (r && c->real) keep_files(c->real, 1);
    leave();
    if (c->wake >= 0) close(c->wake);
    free(c->gids); free(c->ports); free(c->devg); free(c);
    return r;
}

EXPORT int ibv_query_device(struct ibv_context *ctx, struct ibv_device_attr *a)
{
    NOCANCEL;
    enter(); int r = query_dev(((struct vctx *)ctx)->real, a); leave(); return r;
}

static struct vport *port_of(struct vctx *c, uint8_t port)
{
    for (int i = 0; i < c->n_ports; i++) if (c->ports[i].port == port) return &c->ports[i];
    struct vport p = { .port = port };
    if (PUSHP(c->ports, c->n_ports, p)) { lost("ports"); return NULL; }
    return &c->ports[c->n_ports - 1];
}

/* NCCL sends its peers the LID and GID it reads once: keep showing those.
 * Inside the gate (the caller's enter). */
static int port_read(struct vctx *c, uint8_t port, struct _compat_ibv_port_attr *attr)
{
    int r = R.query_port(c->real, port, attr);
    if (!r) {
        struct ibv_port_attr *a = (struct ibv_port_attr *)attr;
        omu_lock();
        struct vport *p = port_of(c, port);
        if (p && !p->queried) p->queried = 1, p->old_lid = p->cur_lid = a->lid, p->link_layer = a->link_layer;
        if (p) a->lid = p->old_lid;  /* else the real one, as without this library */
        omu_unlock_log();
    }
    return r;
}

EXPORT int (ibv_query_port)(struct ibv_context *ctx, uint8_t port, struct _compat_ibv_port_attr *attr)
{
    NOCANCEL;
    enter();
    int r = port_read((struct vctx *)ctx, port, attr);
    leave();
    return r;
}

#ifndef NVSNAP_IBV_SYSFS
#define NVSNAP_IBV_SYSFS "/sys/class/infiniband"
#endif

/* The type (enum ibv_gid_type) of entry index of c's port, -1 if it cannot
 * be told: IB on an InfiniBand port; else what ibv_query_gid_ex reports
 * (rdma-core 32 and later), or else what the kernel's sysfs says, where
 * NCCL reads it ("IB/RoCE v1", "RoCE v2"). */
static int gid_type(struct vctx *c, uint8_t port, int index)
{
    struct ibv_port_attr pa;
    memset(&pa, 0, sizeof(pa));
    if (!R.query_port(c->real, port, (struct _compat_ibv_port_attr *)&pa) && pa.link_layer == IBV_LINK_LAYER_INFINIBAND)
        return IBV_GID_TYPE_IB;
    struct ibv_gid_entry e;
    if (R.query_gid_ex && index >= 0 && !R.query_gid_ex(c->real, port, index, &e, 0, sizeof(e))) return e.gid_type;
    char p[256], t[32] = "";
    snprintf(p, sizeof(p), "%s/%s/ports/%u/gid_attrs/types/%d", NVSNAP_IBV_SYSFS, c->cur, port, index);
    FILE *f = fopen(p, "re");
    if (!f) return -1;
    int ok = fgets(t, sizeof(t), f) != NULL;
    fclose(f);
    if (ok && !strncmp(t, "RoCE v2", 7)) return IBV_GID_TYPE_ROCE_V2;
    if (ok && !strncmp(t, "IB/RoCE v1", 10)) return IBV_GID_TYPE_ROCE_V1;  /* not an InfiniBand port */
    return -1;
}

/* The process's RDMA devices (at most NVSNAP_IBV_MAX_DEVS) in PCI address
 * order, or by name when sysfs gives none of them an address. A pod given some of a node's
 * NICs can get another subset when it is replaced (rdma_vf_rail2 and 3 in
 * place of rail0 and 1): the restore then opens, in place of each device
 * the checkpoint used, the one at the same position here. */
#ifndef NVSNAP_IBV_MAX_DEVS  /* a test builds with its own */
#define NVSNAP_IBV_MAX_DEVS 64
#endif
#define NVSNAP_IBV_MAX_GPUS 64
#ifndef NVSNAP_IBV_PCI_DEVICES  /* tests build with their own */
#define NVSNAP_IBV_PCI_DEVICES "/sys/bus/pci/devices"
#endif
/* rel[j]: how many leading components the NIC's sysfs path shares with
 * CUDA device j's, the depth of their common PCIe ancestor (the same
 * switch, root port or host bridge). A position proves nothing alone: a
 * device opens in another's place only where it sits as that one did
 * relative to every GPU. */
struct devname { char pci[256], name[IBV_SYSFS_NAME_MAX]; unsigned char rel[NVSNAP_IBV_MAX_GPUS]; };
static struct devname cap_devs[NVSNAP_IBV_MAX_DEVS];  /* at the last release */
static int n_cap_devs, cap_basis;  /* dev_order's basis at that release */
static int cap_gpus;  /* dev_order's GPU count at that release, -1 when the topology could not be read */

static int devname_cmp(const void *a, const void *b)
{
    const struct devname *x = a, *y = b;
    int r = strcmp(x->pci, y->pci);
    return r ? r : strcmp(x->name, y->name);
}

/* *basis: what the order is by. ORDER_PCI when every device has a PCI
 * address, ORDER_NAME when none has, ORDER_NONE when some have and others
 * not (a sysfs read failed): that order is not the NICs', and no device
 * may be matched by position. Two orders are comparable only on the same
 * basis: a PCI order and a name order say nothing about each other. */
enum { ORDER_NONE, ORDER_PCI, ORDER_NAME, ORDER_MANY };

/* The CUDA calls the topology needs, looked up before omu (a lookup takes
 * the loader lock). NULL when the process has no libcuda loaded. */
static CUresult (*topo_count)(int *), (*topo_get)(CUdevice *, int), (*topo_bus)(char *, int, CUdevice);
static void topo_syms(void)
{
    /* Once found, kept: libcuda is never unloaded from a CUDA process. */
    if (__atomic_load_n(&topo_bus, __ATOMIC_ACQUIRE)) return;
    void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
    if (!cu) return;
    *(void **)&topo_count = dlsym(cu, "cuDeviceGetCount");
    *(void **)&topo_get = dlsym(cu, "cuDeviceGet");
    void *b = dlsym(cu, "cuDeviceGetPCIBusId");
    if (topo_count && topo_get) __atomic_store_n((void **)&topo_bus, b, __ATOMIC_RELEASE);
    dlclose(cu);  /* the NOLOAD reference only: libcuda stays */
}

/* The PCI bus ID of each CUDA device (by ordinal) now, as gpushare's
 * "load" passes them from nvsnap-gpu-suspend (nvsnap_ibv_gpus): inside a
 * process restored onto other GPUs the driver still reports the bus IDs of
 * the GPUs captured, so only a process started fresh can tell them.
 * n_gpu_bus: their count; 0 when none was passed, -1 when gpushare could
 * not tell every device's (then no device may be matched by position).
 * gpus_told: a "load" passed them (or none) at least once: the process may
 * run on other GPUs than its driver reports from then on. Under omu. */
static char gpu_bus[NVSNAP_IBV_MAX_GPUS][32];
static int n_gpu_bus, gpus_told;

EXPORT void nvsnap_ibv_gpus(int n, const char (*ids)[32])
{
    NOCANCEL;
    char l[400] = "";
    size_t o = 0;
    omu_lock();
    gpus_told = 1;
    n_gpu_bus = n < 0 || n > NVSNAP_IBV_MAX_GPUS || (n && !ids) ? -1 : n;
    for (int j = 0; j < n_gpu_bus; j++) {
        memcpy(gpu_bus[j], ids[j], sizeof(gpu_bus[j]));
        gpu_bus[j][sizeof(gpu_bus[j]) - 1] = 0;
        if (!gpu_bus[j][0] || strchr(gpu_bus[j], '/') || gpu_bus[j][0] == '.') n_gpu_bus = -1;
        if (o < sizeof(l)) o += (size_t)snprintf(l + o, sizeof(l) - o, "%s%s", j ? " " : "", gpu_bus[j]);
    }
    /* Two devices on one bus ID: one of them is wrong (fail closed). */
    int dup = 0;
    for (int j = 0; j < n_gpu_bus && !dup; j++)
        for (int i = 0; i < j && !dup; i++) dup = !strcasecmp(gpu_bus[i], gpu_bus[j]);
    if (dup) n_gpu_bus = -1;
    int k = n_gpu_bus;
    omu_unlock_log();
    if (k > 0) logf_("the GPUs' PCI bus IDs now, by device ordinal (from nvsnap-gpu-suspend): %s", l);
    else logf_("the GPUs' PCI bus IDs now are %s: no RDMA device is matched by position",
               dup ? "not known (two devices were told the same one)"
               : k ? "not known for every device" : "not known (nvsnap-gpu-suspend sent none)");
}

static int shared_depth(const char *a, const char *b)
{
    int d = 0;
    for (;;) {
        size_t la = strcspn(a, "/"), lb = strcspn(b, "/");
        if (la != lb || strncmp(a, b, la)) return d;
        d += la > 0;
        if (!a[la] || !b[lb]) return d;
        a += la + 1, b += lb + 1;
    }
}

/* The sysfs paths of the process's CUDA devices, in ordinal order; their
 * count, or -1 when any cannot be read (no libcuda, no device, too many),
 * -2 when no bus IDs were passed where they are needed. The bus IDs are
 * the ones the last "load" passed (nvsnap_ibv_gpus): after a restore the
 * driver's are the captured GPUs'. Only before any "load" (the first
 * release) are the driver's the GPUs'. Under omu. */
static int gpu_paths(char (*g)[PATH_MAX], int restoring)
{
    int n = 0;
    if (n_gpu_bus < 0) return -1;
    if (n_gpu_bus > 0) n = n_gpu_bus;
    else if (restoring || gpus_told) return -2;
    else if (!topo_count || !topo_get || !topo_bus || topo_count(&n) != CUDA_SUCCESS || n < 1 || n > NVSNAP_IBV_MAX_GPUS)
        return -1;
    for (int j = 0; j < n; j++) {
        CUdevice d;
        char id[32], p[sizeof(NVSNAP_IBV_PCI_DEVICES) + 40];
        if (n_gpu_bus > 0) snprintf(id, sizeof(id), "%s", gpu_bus[j]);
        else if (topo_get(&d, j) != CUDA_SUCCESS || topo_bus(id, sizeof(id), d) != CUDA_SUCCESS) return -1;
        for (char *c = id; *c; c++) *c = (char)tolower((unsigned char)*c);
        snprintf(p, sizeof(p), NVSNAP_IBV_PCI_DEVICES "/%s", id);
        if (!realpath(p, g[j])) return -1;
    }
    return n;
}

/* *gpus: the CUDA device count the rel fields cover, -1 when the
 * topology could not be read (then no device may be matched by position). */
static int dev_order(struct ibv_device **l, int nd, struct devname *o, int *basis, int *gpus, int restoring)
{
    static char g[NVSNAP_IBV_MAX_GPUS][PATH_MAX];
    int n = 0, with = 0, ng = gpu_paths(g, restoring);
    /* More devices than fit: a truncated order is not the NICs' order. */
    if (nd > NVSNAP_IBV_MAX_DEVS) {
        *basis = ORDER_MANY, *gpus = -1;
        return 0;
    }
    for (int i = 0; i < nd; i++, n++) {
        char p[IBV_SYSFS_PATH_MAX + 16], t[256], np[PATH_MAX];
        snprintf(o[n].name, sizeof(o[n].name), "%s", R.get_device_name(l[i]));
        snprintf(p, sizeof(p), "%s/device", l[i]->ibdev_path);
        ssize_t k = l[i]->ibdev_path[0] ? readlink(p, t, sizeof(t) - 1) : -1;
        t[k > 0 ? k : 0] = 0;
        const char *b = strrchr(t, '/');
        snprintf(o[n].pci, sizeof(o[n].pci), "%s", b ? b + 1 : t);
        with += !!o[n].pci[0];
        memset(o[n].rel, 0, sizeof(o[n].rel));
        if (ng > 0 && (!l[i]->ibdev_path[0] || !realpath(p, np))) ng = -1;
        for (int j = 0; j < ng; j++) o[n].rel[j] = (unsigned char)shared_depth(np, g[j]);
    }
    *basis = with == n && n ? ORDER_PCI : with == 0 ? ORDER_NAME : ORDER_NONE;
    *gpus = ng;
    qsort(o, n, sizeof(*o), devname_cmp);
    return n;
}

static int gid_cached(struct vctx *c, uint8_t port, int index, union ibv_gid *gid)
{
    int found = 0;
    omu_lock();
    for (int i = 0; i < c->n_gids && !found; i++)
        if (c->gids[i].port == port && c->gids[i].index == index) *gid = c->gids[i].old, found = 1;
    omu_unlock_log();
    return found;
}

/* Reads and records an entry NCCL has not read yet. Inside the gate (the
 * caller's enter). */
static int gid_read(struct vctx *c, uint8_t port, int index, union ibv_gid *gid)
{
    if (gid_cached(c, port, index, gid)) return 0;
    int r = R.query_gid(c->real, port, index, gid);
    if (r) return r;
    /* Its type too: a restore must use an entry of the same type, or the
     * queue pair's RoCE version differs from its peer's. */
    struct vgid g = { .port = port, .index = index, .old = *gid, .cur = *gid, .cur_index = index,
                      .type = gid_type(c, port, index) };
    omu_lock();
    for (int i = 0; i < c->n_gids; i++)  /* another thread recorded it meanwhile */
        if (c->gids[i].port == port && c->gids[i].index == index) { *gid = c->gids[i].old; omu_unlock_log(); return 0; }
    /* Inside the call: a suspend waits for it, so a loss here refuses that suspend. */
    if (PUSHP(c->gids, c->n_gids, g)) lost("GIDs");
    omu_unlock_log();
    return 0;
}

EXPORT int ibv_query_gid(struct ibv_context *ctx, uint8_t port, int index, union ibv_gid *gid)
{
    NOCANCEL;
    struct vctx *c = (struct vctx *)ctx;
    if (gid_cached(c, port, index, gid)) return 0;
    enter();
    int r = gid_read(c, port, index, gid);
    leave();
    return r;
}

EXPORT int ibv_query_pkey(struct ibv_context *ctx, uint8_t port, int index, __be16 *pkey)
{
    NOCANCEL;
    enter(); int r = R.query_pkey(((struct vctx *)ctx)->real, port, index, pkey); leave(); return r;
}

int ibv_query_port_speed(struct ibv_context *ctx, uint8_t port, uint64_t *speed);
EXPORT int ibv_query_port_speed(struct ibv_context *ctx, uint8_t port, uint64_t *speed)
{
    NOCANCEL;
    if (!R.query_port_speed) return EOPNOTSUPP;
    enter(); int r = R.query_port_speed(((struct vctx *)ctx)->real, port, speed); leave(); return r;
}

EXPORT struct ibv_pd *ibv_alloc_pd(struct ibv_context *ctx)
{
    NOCANCEL;
    struct vctx *c = (struct vctx *)ctx;
    enter();
    struct ibv_pd *r = R.alloc_pd(c->real);
    struct vpd *p = r ? calloc(1, sizeof(*p)) : NULL;
    if (p) {
        p->c = c; p->real = r; p->v.context = ctx; p->v.handle = r->handle;
        omu_lock();
        if (PUSHP(pds, n_pds, p)) lost("protection domains");
        omu_unlock_log();
    } else if (r) {
        R.dealloc_pd(r), errno = ENOMEM;
    }
    leave();
    return p ? &p->v : NULL;
}

/* The destroy wrappers drop an object's tracking only once the provider has
 * destroyed it. A refused destroy (EBUSY: a queue pair still uses the CQ or
 * PD) leaves the object as it was, so NCCL can destroy it later and a
 * suspend still sees it. Inside the gate, so no suspend runs in between. */
EXPORT int ibv_dealloc_pd(struct ibv_pd *pd)
{
    NOCANCEL;
    struct vpd *p = (struct vpd *)pd;
    enter();
    int r = p->real ? R.dealloc_pd(p->real) : 0;
    if (!r) {
        omu_lock();
        drop((void **)pds, &n_pds, p);
        omu_unlock_log();
    }
    leave();
    if (!r) free(p);
    return r;
}

static int key_used(struct u32map *m, uint32_t k)
{
    uint32_t v;
    return !map_get(m, k, &v);
}

/* Called inside the gate (the caller registered r there). Once a restore
 * has translated keys, a new registration's real lkey may be a key NCCL
 * still uses for an older one (whose real key is now another): it then
 * gets a visible lkey of its own. An lkey never leaves the process, so any
 * unused value does. Every lkey has its entry from then on, so a visible
 * key is never taken for a real one. (An rkey goes to peers as it is.) */
/* call registers once; again while the rkey it gets is taken (rkey_taken),
 * holding the taken ones so the provider cannot hand them back, then
 * releases those. NULL with EAGAIN after FRESH_TRIES. Inside the gate. */
#define REG_FRESH(p, call) ({                                                                     \
        struct ibv_mr *h_[FRESH_TRIES], *x_ = (call);                                             \
        int nh_ = 0, t_ = 0, e_ = x_ ? 0 : errno;                                                 \
        while (x_) {                                                                              \
            dev_scan((p)->c);                                                                     \
            omu_lock(); t_ = rkey_taken((p)->c, x_->rkey); omu_unlock_log(); \
            if (!t_) break;                                                                       \
            if (nh_ == FRESH_TRIES) { if (R.dereg_mr(x_)) stranded("registration"); x_ = NULL; e_ = EAGAIN; break; } \
            h_[nh_++] = x_;                                                                       \
            if (!(x_ = (call))) e_ = errno;  /* the provider's reason, not a collision */          \
        }                                                                                         \
        for (int i_ = 0; i_ < nh_; i_++) if (R.dereg_mr(h_[i_])) stranded("registration");      \
        if (e_ == EAGAIN) logf_("a registration kept getting rkeys peers translate (%d tries): refused", FRESH_TRIES); \
        if (!x_) errno = e_;                                                                      \
        x_; })

/* Set by new_mr when r's rkey was reserved after REG_FRESH checked it (a
 * remap between the check and the record): r is deregistered, and the
 * caller registers again (REG). */
static __thread int mr_raced;

static struct ibv_mr *new_mr(struct vpd *p, struct ibv_mr *r, int kind, int access, uint64_t iova,
                             uint64_t off, size_t dsize, void *addr, size_t len)
{
    mr_raced = 0;
    if (!r) return NULL;
    struct vmr *m = calloc(1, sizeof(*m));
    if (!m) { R.dereg_mr(r); errno = ENOMEM; return NULL; }
    m->pd = p; m->real = r; m->kind = kind; m->access = access; m->iova = iova;
    m->dmabuf_off = off; m->dmabuf_size = dsize;
    m->v = *r;
    m->v.context = &p->c->v; m->v.pd = &p->v; m->v.addr = addr; m->v.length = len;
    omu_lock();
    if (rkey_taken(p->c, r->rkey)) {  /* checked and recorded under one omu hold */
        omu_unlock_log();
        free(m);
        if (R.dereg_mr(r)) stranded("registration");
        mr_raced = 1;
        errno = EAGAIN;
        return NULL;
    }
    struct u32map *lk = &p->c->lkeys;
    if (lk->t) {
        static uint32_t next = 0x80000000u;
        if (key_used(lk, m->v.lkey) && __atomic_load_n(&translated, __ATOMIC_SEQ_CST))
            do m->v.lkey = next++; while (m->v.lkey == 0xffffffff || key_used(lk, m->v.lkey));
        if (map_put(lk, m->v.lkey, r->lkey)) {
            /* Without its entry the data path would post another
             * registration's real key: fail as the real verbs do. */
            omu_unlock_log();
            if (R.dereg_mr(r)) stranded("registration");
            free(m);
            errno = ENOMEM;
            return NULL;
        }
    }
    if (PUSHP(mrs, n_mrs, m)) lost("memory registrations");
    omu_unlock_log();
    return &m->v;
}

/* new_mr(REG_FRESH(...)) again while the record finds the rkey reserved
 * since the check, within FRESH_TRIES. */
#define REG(p, call, ...) ({                                                                     \
        struct ibv_mr *m_ = NULL;                                                                 \
        for (int a_ = 0; a_ < FRESH_TRIES; a_++)                                                  \
            if ((m_ = new_mr(p, REG_FRESH(p, call), __VA_ARGS__)) || !mr_raced) break;            \
        m_; })

EXPORT struct ibv_mr *(ibv_reg_mr)(struct ibv_pd *pd, void *addr, size_t len, int access)
{
    NOCANCEL;
    struct vpd *p = (struct vpd *)pd;
    enter();
    struct ibv_mr *r = REG(p, R.reg_mr(p->real, addr, len, access), MR_PLAIN, access, (uintptr_t)addr, 0, 0, addr, len);
    leave();
    return r;
}

EXPORT struct ibv_mr *ibv_reg_mr_iova2(struct ibv_pd *pd, void *addr, size_t len, uint64_t iova, unsigned access)
{
    NOCANCEL;
    struct vpd *p = (struct vpd *)pd;
    if (!R.reg_mr_iova2) { errno = EOPNOTSUPP; return NULL; }
    enter();
    struct ibv_mr *r = REG(p, R.reg_mr_iova2(p->real, addr, len, iova, access), MR_IOVA2, access, iova, 0, 0, addr, len);
    leave();
    return r;
}

/* GPU memory: NCCL registers [iova, iova + len) through a dma-buf of the
 * range that starts offset bytes before iova, then closes the dma-buf. The
 * restore gets a new dma-buf of the same range from CUDA. */
EXPORT struct ibv_mr *ibv_reg_dmabuf_mr(struct ibv_pd *pd, uint64_t off, size_t len, uint64_t iova, int fd, int access)
{
    NOCANCEL;
    struct vpd *p = (struct vpd *)pd;
    if (!R.reg_dmabuf_mr) { errno = EOPNOTSUPP; return NULL; }
    off_t size = lseek(fd, 0, SEEK_END);
    enter();
    struct ibv_mr *r = REG(p, R.reg_dmabuf_mr(p->real, off, len, iova, fd, access), MR_DMABUF, access, iova, off,
                              size > 0 ? (size_t)size : off + len, (void *)(uintptr_t)iova, len);
    leave();
    return r;
}

EXPORT int ibv_dereg_mr(struct ibv_mr *mr)
{
    NOCANCEL;
    struct vmr *m = (struct vmr *)mr;
    enter();
    int r = m->real ? R.dereg_mr(m->real) : 0;
    if (!r) {
        omu_lock();
        drop((void **)mrs, &n_mrs, m);
        omu_unlock_log();
    }
    leave();
    if (!r) free(m);
    return r;
}

EXPORT struct ibv_cq *ibv_create_cq(struct ibv_context *ctx, int cqe, void *cq_context,
                                    struct ibv_comp_channel *ch, int vec)
{
    NOCANCEL;
    struct vctx *c = (struct vctx *)ctx;
    if (ch) { errno = EOPNOTSUPP; return NULL; }  /* not re-creatable here: NCCL polls */
    enter();
    struct ibv_cq *r = R.create_cq(c->real, cqe, cq_context, NULL, vec);
    struct vcq *q = r ? calloc(1, sizeof(*q)) : NULL;
    if (q) {
        r->cq_context = &q->v;  /* an async event names its shadow through it (see event_obj) */
        q->c = c; q->real = r; q->comp_vector = vec;
        q->v.context = ctx; q->v.cq_context = cq_context; q->v.cqe = r->cqe; q->v.handle = r->handle;
        pthread_mutex_init(&q->v.mutex, NULL);
        pthread_cond_init(&q->v.cond, NULL);
        omu_lock();
        if (PUSHP(cqs, n_cqs, q)) lost("completion queues");
        omu_unlock_log();
    } else if (r) {
        R.destroy_cq(r), errno = ENOMEM;
    }
    leave();
    return q ? &q->v : NULL;
}

EXPORT int ibv_destroy_cq(struct ibv_cq *cq)
{
    NOCANCEL;
    struct vcq *q = (struct vcq *)cq;
    enter();
    int r = q->real ? R.destroy_cq(q->real) : 0;
    if (!r) {
        omu_lock();
        drop((void **)cqs, &n_cqs, q);
        omu_unlock_log();
    }
    leave();
    if (!r) free(q->held), free(q);
    return r;
}

EXPORT struct ibv_qp *ibv_create_qp(struct ibv_pd *pd, struct ibv_qp_init_attr *ia)
{
    NOCANCEL;
    struct vpd *p = (struct vpd *)pd;
    if (ia->srq || ia->qp_type != IBV_QPT_RC) {
        __atomic_store_n(&unsupported, 1, __ATOMIC_SEQ_CST);
        logf_("queue pair type %d%s: this process cannot be checkpointed", ia->qp_type, ia->srq ? " with an SRQ" : "");
    }
    struct ibv_qp_init_attr a = *ia;
    enter();
    a.send_cq = ((struct vcq *)ia->send_cq)->real;
    a.recv_cq = ((struct vcq *)ia->recv_cq)->real;
    int raced = 0;
again:;
    struct ibv_qp *r = R.create_qp(p->real, &a), *held[FRESH_TRIES];
    /* Again while its number is one peers translate (qpn_taken), holding
     * the taken ones so the provider cannot hand them back. err: why there
     * is none, the provider's errno unless every try collided. */
    int nh = 0, err = r ? 0 : errno;
    while (r) {
        dev_scan(p->c);
        omu_lock();
        int taken = qpn_taken(p->c, r->qp_num);
        omu_unlock_log();
        if (!taken) break;
        if (nh == FRESH_TRIES) { if (R.destroy_qp(r)) stranded("queue pair"); r = NULL; err = EAGAIN; break; }
        held[nh++] = r;
        if (!(r = R.create_qp(p->real, &a))) err = errno;
    }
    for (int i = 0; i < nh; i++) if (R.destroy_qp(held[i])) stranded("queue pair");
    if (!r) {
        if (err == EAGAIN) logf_("a queue pair kept getting numbers peers translate (%d tries): refused", FRESH_TRIES);
        errno = err;
        leave();
        return NULL;
    }
    struct vqp *q = r ? calloc(1, sizeof(*q)) : NULL;
    if (!q) {
        if (r) R.destroy_qp(r), errno = ENOMEM;
        leave();
        return NULL;
    }
    ia->cap = a.cap;
    r->qp_context = &q->v;  /* an async event names its shadow through it (see event_obj) */
    q->pd = p; q->real = r; q->init = *ia; q->remote = -1;
    pthread_mutex_init(&q->rmu, NULL);
    q->v = *r;
    q->v.context = pd->context; q->v.pd = pd; q->v.send_cq = ia->send_cq; q->v.recv_cq = ia->recv_cq;
    q->v.qp_context = ia->qp_context;
    pthread_mutex_init(&q->v.mutex, NULL);
    pthread_cond_init(&q->v.cond, NULL);
    omu_lock();
    if (qpn_taken(p->c, r->qp_num)) {  /* reserved since the check: checked and recorded under one omu hold */
        omu_unlock_log();
        pthread_mutex_destroy(&q->rmu), pthread_mutex_destroy(&q->v.mutex), pthread_cond_destroy(&q->v.cond);
        free(q);
        if (R.destroy_qp(r)) stranded("queue pair");
        if (++raced < FRESH_TRIES) goto again;
        logf_("a queue pair kept getting numbers peers translate (%d tries): refused", FRESH_TRIES);
        errno = EAGAIN;
        leave();
        return NULL;
    }
    /* Completions are named through this map. Before any restore every
     * entry maps a number to itself, so a missing one reads the same; after
     * one, it may still hold a destroyed queue pair's number for another:
     * without the entry, fail as the real verbs do out of memory. */
    int e = map_put(&q->pd->c->qpn_v, r->qp_num, r->qp_num);
    if (e && !__atomic_load_n(&translated, __ATOMIC_SEQ_CST)) lost("queue pair numbers"), e = 0;
    if (e) {
        omu_unlock_log();
        if (R.destroy_qp(r)) stranded("queue pair");
        pthread_mutex_destroy(&q->rmu);
        pthread_mutex_destroy(&q->v.mutex);
        pthread_cond_destroy(&q->v.cond);
        free(q);
        leave();
        errno = ENOMEM;
        return NULL;
    }
    if (PUSHP(qps, n_qps, q)) lost("queue pairs");
    q->slot = qslot_add(q);
    if (q->slot < 0) logf_("queue pair %u: no slot left to track its receives: this process cannot be checkpointed", r->qp_num);
    if (q->slot >= 0 && map_put(&q->pd->c->qpn_slot, r->qp_num, q->slot)) lost("queue pair slots");
    omu_unlock_log();
    leave();
    return &q->v;
}

static int pick_gid(struct vctx *c, struct vgid *g);
static const char *gid_type_name(int t);

EXPORT int ibv_modify_qp(struct ibv_qp *qp, struct ibv_qp_attr *a, int mask)
{
    NOCANCEL;
    struct vqp *q = (struct vqp *)qp;
    int k = !(mask & IBV_QP_STATE) ? -1 : a->qp_state == IBV_QPS_INIT ? 0 : a->qp_state == IBV_QPS_RTR ? 1
            : a->qp_state == IBV_QPS_RTS ? 2 : -1;
    enter();
    /* NCCL connects it itself, after a restore: with the GID, LID and queue
     * pair number its peer showed it (the ones from before the restore, or
     * the real ones of a queue pair made since), and its own GID index from
     * before. The provider gets the current ones; NCCL's stay recorded
     * (attr), as a later restore's connect translates from them. ri: the
     * peer's port in the last exchange, so its rkeys are translated too. */
    struct ibv_qp_attr t;
    const struct ibv_qp_attr *pa = a;
    int ri = -1;
    if (k == 1 && (mask & IBV_QP_AV)) {
        t = *a, pa = &t;
        int i = rport_of(&t.ah_attr, mask & IBV_QP_DEST_QPN ? t.dest_qp_num : 0xffffffff, 1);
        if (i >= 0 && rports[i].port) {
            uint32_t x;
            if (t.ah_attr.is_global) t.ah_attr.grh.dgid = rports[i].cur;
            t.ah_attr.dlid = rports[i].cur_lid;
            /* A queue pair its peer re-created, or one captured at INIT
             * (NCCL had not connected it either) */
            if ((mask & IBV_QP_DEST_QPN) &&
                (!map_get(&rports[i].qpns, t.dest_qp_num, &x) || !map_get(&rports[i].iqpns, t.dest_qp_num, &x)))
                t.dest_qp_num = x;
            ri = i;
        }
        if (t.ah_attr.is_global) {
            struct vctx *c = q->pd->c;
            int port = q->mask[0] & IBV_QP_PORT ? q->attr[0].port_num : 1;
            /* Once, from NCCL's index: two entries may have swapped (3 -> 4, 4 -> 3).
             * An entry no queue pair used at the restore is looked for now;
             * none of its address family and type here fails the connection. */
            /* The provider is asked without omu (a query that stalls must
             * not hold up a fence's stop_calls): a copy is resolved, and
             * published only if the entry is still the stale one copied. */
            int none = 0, at = -1;
            struct vgid e;
            omu_lock();
            for (int g = 0; g < c->n_gids && at < 0; g++)
                if (c->gids[g].port == port && c->gids[g].index == a->ah_attr.grh.sgid_index) e = c->gids[g], at = g;
            omu_unlock_log();
            if (at >= 0 && e.stale && c->real) {
                if (pick_gid(c, &e)) {
                    none = 1;
                    logf_("%s port %d: no GID of the address family and type (%s) index %d had: connection refused",
                          c->cur, port, gid_type_name(e.type), e.index);
                } else {
                    omu_lock();
                    struct vgid *x = at < c->n_gids ? &c->gids[at] : NULL;
                    if (x && x->stale && x->port == e.port && x->index == e.index)
                        x->cur = e.cur, x->cur_index = e.cur_index, x->stale = 0;
                    omu_unlock_log();
                }
            }
            if (at >= 0) t.ah_attr.grh.sgid_index = e.cur_index;
            if (none) {
                leave();
                return EINVAL;
            }
        }
    }
    int r = R.modify_qp(q->real, (struct ibv_qp_attr *)pa, mask);
    if (!r && k == 1 && (mask & IBV_QP_AV)) {
        q->remote = ri;
        if (ri >= 0) __atomic_store_n(&translated, 1, __ATOMIC_SEQ_CST);
    }
    if (!r && k == 0 && q->mask[0]) {
        /* INIT to INIT: what this call leaves out stays as it was (the
         * port above all: every used port is checked by it). */
        struct ibv_qp_attr m = *a;
        int had = q->mask[0] & ~mask;
        if (had & IBV_QP_PKEY_INDEX) m.pkey_index = q->attr[0].pkey_index;
        if (had & IBV_QP_PORT) m.port_num = q->attr[0].port_num;
        if (had & IBV_QP_ACCESS_FLAGS) m.qp_access_flags = q->attr[0].qp_access_flags;
        if (had & IBV_QP_QKEY) m.qkey = q->attr[0].qkey;
        q->attr[0] = m, q->mask[0] = mask | had;
    } else if (!r && k >= 0) q->attr[k] = *a, q->mask[k] = mask;
    if (!r && ((mask & IBV_QP_ALT_PATH) || (k != 0 && (mask & IBV_QP_PORT)))) {
        /* Only the port set at INIT is tracked (checked at a restore by
         * position, translated by the exchange): refuse rather than
         * restore a queue pair on a port nobody checked. */
        if (!__atomic_exchange_n(&q->path_moved, 1, __ATOMIC_SEQ_CST))
            logf_("queue pair %u: %s: this process cannot be checkpointed while it lives", q->v.qp_num,
                  mask & IBV_QP_ALT_PATH ? "an alternate path was set (its port is not tracked)"
                  : "its port was set after INIT (only the port at INIT is tracked)");
    }
    if (!r && (mask & IBV_QP_STATE)) q->v.state = a->qp_state;
    if (!r && k == 0 && (mask & IBV_QP_PORT)) {
        /* The port's link layer as the queue pair starts to use it: a
         * restore by position checks every used port against it, also one
         * NCCL never queried (a queue pair captured at INIT). One that
         * cannot be read makes the queue pair refuse the capture. */
        struct ibv_port_attr pa;
        int e = port_read(q->pd->c, a->port_num, (struct _compat_ibv_port_attr *)&pa);
        if (e) logf_("queue pair %u: its port %d could not be read (%s): this process cannot be checkpointed while it "
                     "lives", q->v.qp_num, a->port_num, strerror(e));
        __atomic_store_n(&q->no_addr, e != 0, __ATOMIC_SEQ_CST);
    }
    if (!r && k >= 1) {  /* NCCL connected it itself (it was not connected at the capture): not for "connect" */
        omu_lock();
        q->fresh = 0, q->rtr.set = 0;
        omu_unlock_log();
    }
    if (!r && k == 1) {
        /* The port's GID and LID identify this queue pair to its peer's
         * exchange. Read in the same counted call as the move to RTR, so a
         * fence that accepts the queue pair finds its address recorded; one
         * that cannot be read makes the queue pair refuse the capture. */
        struct vctx *c = q->pd->c;
        int port = q->mask[0] & IBV_QP_PORT ? q->attr[0].port_num : 1;
        int idx = a->ah_attr.is_global ? a->ah_attr.grh.sgid_index : 0;
        union ibv_gid g;
        struct ibv_port_attr pa;
        int e = gid_read(c, port, idx, &g);
        if (!e) e = port_read(c, port, (struct _compat_ibv_port_attr *)&pa);
        if (e) logf_("queue pair %u: its port %d address (GID index %d, LID) could not be read (%s): this process "
                     "cannot be checkpointed while it lives", q->v.qp_num, port, idx, strerror(e));
        __atomic_store_n(&q->no_addr, e != 0, __ATOMIC_SEQ_CST);
    }
    leave();
    return r;
}

EXPORT int ibv_query_qp(struct ibv_qp *qp, struct ibv_qp_attr *a, int mask, struct ibv_qp_init_attr *ia)
{
    NOCANCEL;
    struct vqp *q = (struct vqp *)qp;
    enter(); int r = R.query_qp(q->real, a, mask, ia); leave();
    if (!r && ia) ia->send_cq = q->v.send_cq, ia->recv_cq = q->v.recv_cq, ia->srq = NULL;
    if (!r && (mask & IBV_QP_DEST_QPN) && q->mask[1] & IBV_QP_DEST_QPN) a->dest_qp_num = q->attr[1].dest_qp_num;
    return r;
}

EXPORT int ibv_destroy_qp(struct ibv_qp *qp)
{
    NOCANCEL;
    struct vqp *q = (struct vqp *)qp;
    enter();
    int r = q->real ? R.destroy_qp(q->real) : 0;
    if (!r) {
        omu_lock();
        drop((void **)qps, &n_qps, q);
        if (q->slot >= 0) __atomic_store_n(&qslots[q->slot / QCHUNK][q->slot % QCHUNK], NULL, __ATOMIC_SEQ_CST);
        omu_unlock_log();
    }
    leave();
    if (r) return r;
    pthread_mutex_lock(&q->rmu);
    free(q->recvs);  /* the shadow itself is kept: a poll may still be reading it */
    q->recvs = NULL, q->n_recvs = q->cap_recvs = 0;
    pthread_mutex_unlock(&q->rmu);
    return r;
}

EXPORT int ibv_query_ece(struct ibv_qp *qp, struct ibv_ece *ece)
{
    NOCANCEL;
    if (!R.query_ece) return EOPNOTSUPP;
    enter(); int r = R.query_ece(((struct vqp *)qp)->real, ece); leave(); return r;
}

EXPORT int ibv_set_ece(struct ibv_qp *qp, struct ibv_ece *ece)
{
    NOCANCEL;
    struct vqp *q = (struct vqp *)qp;
    if (!R.set_ece) return EOPNOTSUPP;
    enter();
    int r = R.set_ece(q->real, ece);
    if (!r) q->ece = *ece, q->has_ece = 1;
    leave();
    return r;
}

/* Events NCCL got for a queue pair or completion queue and has not
 * acknowledged yet, with the real object the acknowledgement goes to. The
 * provider's destroy of that object waits for it, so a suspend destroys
 * nothing while any is out, and an acknowledgement needs only amu, never
 * omu (which a suspend holds while it destroys). */
struct unacked { void *shadow, *real; };
static struct unacked *unacked; static int n_unacked;
/* Records for when the list cannot grow (out of memory): an event handed
 * out as a shadow must find its real object at the ack. They run out only
 * with 64 events outstanding at once, none acknowledged. */
#define SPARE_UNACKED 64
static struct unacked spare_unacked[SPARE_UNACKED]; static int n_spare_unacked;
static pthread_mutex_t amu = PTHREAD_MUTEX_INITIALIZER;

static void **event_obj(struct ibv_async_event *e, int *cq)
{
    switch (e->event_type) {
    case IBV_EVENT_CQ_ERR:
        *cq = 1;
        return (void **)&e->element.cq;
    case IBV_EVENT_QP_FATAL: case IBV_EVENT_QP_REQ_ERR: case IBV_EVENT_QP_ACCESS_ERR:
    case IBV_EVENT_COMM_EST: case IBV_EVENT_SQ_DRAINED: case IBV_EVENT_PATH_MIG:
    case IBV_EVENT_PATH_MIG_ERR: case IBV_EVENT_QP_LAST_WQE_REACHED:
        *cq = 0;
        return (void **)&e->element.qp;
    default:
        return NULL;
    }
}

static int unacked_count(void)
{
    pthread_mutex_lock(&amu);
    int n = n_unacked + n_spare_unacked;
    pthread_mutex_unlock(&amu);
    return n;
}

/* Async events: wait on the real context's events and on this library's
 * wake, so that a suspend never closes a descriptor a thread waits on. The
 * context's generation, taken with the descriptor, tells a wait that
 * outlived a whole suspend and restore (the descriptor it saw ready is
 * gone, and the new context may have no event: its read would block while
 * holding the gate) from one that can read.
 *
 * The wait itself stays a cancellation point, as the real call's read is:
 * it holds nothing. What is done in the gate (async_arm, async_take) is not
 * cancellable (NOCANCEL), as every other entry point. */
static unsigned async_arm(struct vctx *c, struct pollfd *p)
{
    NOCANCEL;
    enter();
    unsigned gen = __atomic_load_n(&c->gen, __ATOMIC_SEQ_CST);
    p[0] = (struct pollfd){ c->real->async_fd, POLLIN, 0 };
    p[1] = (struct pollfd){ c->wake, POLLIN, 0 };
    leave();
    return gen;
}

#define ASYNC_AGAIN INT_MIN  /* the wait outlived a suspend: wait again */

static int async_take(struct vctx *c, unsigned gen, struct ibv_async_event *ev)
{
    NOCANCEL;
    enter();
    if (__atomic_load_n(&suspended, __ATOMIC_SEQ_CST) || __atomic_load_n(&c->gen, __ATOMIC_SEQ_CST) != gen) {
        leave();
        return ASYNC_AGAIN;
    }
    int r = R.get_async_event(c->real, ev);
    int cq;
    void **obj = r ? NULL : event_obj(ev, &cq);
    if (obj) {
        /* Through the real object's own context field, which holds its
         * shadow: also one whose record failed (out of memory), which
         * no list has. NCCL never gets the provider's object. */
        void *real = *obj;
        *obj = cq ? ((struct ibv_cq *)real)->cq_context : ((struct ibv_qp *)real)->qp_context;
        if (*obj != real) {
            struct unacked u = { *obj, real };
            pthread_mutex_lock(&amu);
            /* Out of memory: a spare record. With none left, NCCL gets
             * the real object, whose ack then reaches it as it is (a
             * shadow would leave it unacknowledged, and its destroy
             * waiting); the process is marked, and the fence refuses. */
            if (PUSHP(unacked, n_unacked, u)) {
                if (n_spare_unacked < SPARE_UNACKED) spare_unacked[n_spare_unacked++] = u;
                else {
                    *obj = real;
                    /* Report shim_oom in the fence reply. Even after dropping
                     * amu a full stderr could hold the event in the gate. */
                    mark_lost();
                }
            }
            pthread_mutex_unlock(&amu);
        }
    }
    leave();
    return r;
}

EXPORT int ibv_get_async_event(struct ibv_context *ctx, struct ibv_async_event *ev)
{
    struct vctx *c = (struct vctx *)ctx;
    for (;;) {
        struct pollfd p[2];
        unsigned gen = async_arm(c, p);
        if (poll(p, 2, -1) < 0 && errno != EINTR) return -1;
        if (p[1].revents) { uint64_t x; ssize_t __attribute__((unused)) n = read(c->wake, &x, sizeof(x)); continue; }
        if (!(p[0].revents & POLLIN)) continue;  /* also a descriptor a suspend closed */
        int r = async_take(c, gen, ev);
        if (r != ASYNC_AGAIN) return r;
    }
}

EXPORT void ibv_ack_async_event(struct ibv_async_event *ev)
{
    NOCANCEL;
    struct ibv_async_event e = *ev;
    int cq;
    void **obj = event_obj(&e, &cq);
    if (obj) {
        pthread_mutex_lock(&amu);
        int found = 0;
        for (int i = 0; !found && i < n_unacked; i++)
            if (unacked[i].shadow == *obj) { *obj = unacked[i].real; unacked[i] = unacked[--n_unacked]; found = 1; }
        for (int i = 0; !found && i < n_spare_unacked; i++)
            if (spare_unacked[i].shadow == *obj) {
                *obj = spare_unacked[i].real;
                spare_unacked[i] = spare_unacked[--n_spare_unacked];
                found = 1;
            }
        pthread_mutex_unlock(&amu);
    }
    R.ack_async_event(&e);
}

/* ── data path ────────────────────────────────────────────────────────── */

#define MARKER 0x6e76736e61706962ULL  /* wr_id of the suspend's fence writes */

/* Records a chain of nr receives, numbered first, first + 1, ... on its
 * queue pair; the caller holds rmu. -1 when the records cannot grow:
 * nothing is recorded then. (A receive with more than RECV_SGE scatter
 * entries is kept cut short; recv_wide marks the process once the
 * provider has accepted it.) */
static int recv_add(struct vqp *q, const struct ibv_recv_wr *wr, size_t nr, uint64_t *first)
{
    if (nr > (size_t)(INT_MAX - q->n_recvs)) return -1;
    if (q->n_recvs + (int)nr > q->cap_recvs) {
        size_t cap = q->cap_recvs ? (size_t)q->cap_recvs : 16;
        while (cap < (size_t)q->n_recvs + nr) cap *= 2;
        if (cap > INT_MAX) cap = INT_MAX;
        struct recv_rec *g = cap > SIZE_MAX / sizeof(*g) ? NULL : realloc(q->recvs, cap * sizeof(*g));
        if (!g) return -1;
        q->recvs = g, q->cap_recvs = (int)cap;
    }
    *first = q->recv_seq;
    for (const struct ibv_recv_wr *w = wr; w; w = w->next) {
        struct recv_rec r = { .wr_id = w->wr_id, .seq = q->recv_seq++,
                              .n = w->num_sge > RECV_SGE ? RECV_SGE : w->num_sge < 0 ? 0 : w->num_sge };
        memcpy(r.sg, w->sg_list, r.n * sizeof(r.sg[0]));
        q->recvs[q->n_recvs++] = r;
    }
    return 0;
}

/* The receives the provider accepted, wr up to (not including) end: one
 * with more than RECV_SGE scatter entries is outstanding cut short in the
 * records, so the process cannot be checkpointed. Returns its count, for
 * the caller to log once rmu is released (a log write may block), else 0.
 * A receive refused (no memory here, a full queue in the provider) never
 * reached the queue: it marks nothing. */
static int recv_wide(const struct ibv_recv_wr *wr, const struct ibv_recv_wr *end)
{
    int wide = 0;
    for (const struct ibv_recv_wr *w = wr; w && w != end; w = w->next)
        if (w->num_sge > RECV_SGE && !__atomic_exchange_n(&unsupported, 1, __ATOMIC_SEQ_CST)) wide = w->num_sge;
    return wide;
}

/* A post the provider rejected from bad_wr on: drop exactly the records made
 * for those receives, numbered from to from + n - 1 (by number, not wr_id,
 * which NCCL may reuse while an older receive with it is still outstanding).
 * The caller holds rmu, as it has since it recorded them. */
static void recv_drop(struct vqp *q, uint64_t from, size_t n)
{
    int k = 0;
    for (int i = 0; i < q->n_recvs; i++)
        if (q->recvs[i].seq - from >= n) q->recvs[k++] = q->recvs[i];
    q->n_recvs = k;
}

/* A successful receive completion with wr_id: retires the oldest record
 * with that wr_id. The completion carries only NCCL's wr_id, which two
 * outstanding receives may share; which one it ends follows from order:
 *   - a queue pair's receive queue completes its receives in the order
 *     they were posted (RC without an SRQ; any other queue pair, and a
 *     failed completion, mark the process uncheckpointable by name);
 *   - the records are in that order too: w_post_recv holds rmu from
 *     recording a post's receives, through the provider's post, to
 *     dropping the ones it rejected, so no other post on the queue pair
 *     records or posts in between, and the numbers (seq) rise in the
 *     order the receives reached the queue;
 * so the oldest outstanding receive with this wr_id is the first record
 * with it, and a record of a receive the provider rejected is gone before
 * any later receive can be posted, let alone complete. The restore posts
 * the records again in the same order. */
static void recv_done(struct vqp *q, uint64_t wr_id)
{
    pthread_mutex_lock(&q->rmu);
    for (int i = 0; i < q->n_recvs; i++)
        if (q->recvs[i].wr_id == wr_id) { memmove(&q->recvs[i], &q->recvs[i + 1], (--q->n_recvs - i) * sizeof(*q->recvs)); break; }
    pthread_mutex_unlock(&q->rmu);
}

static struct vqp *qp_by_real_num(struct vctx *c, uint32_t qpn)
{
    uint32_t s;
    if (map_get(&c->qpn_slot, qpn, &s)) return NULL;
    return __atomic_load_n(&qslots[s / QCHUNK][s % QCHUNK], __ATOMIC_SEQ_CST);
}

static uint32_t lkey_of(struct vctx *c, uint32_t k)
{
    uint32_t v;
    return map_get(&c->lkeys, k, &v) ? k : v;
}

/* A chain's copy with real keys: on the caller's stack up to POST_WR
 * requests and POST_SGE entries (an application thread's stack may be a
 * few KiB), else on the heap. Nothing sized by the chain goes on the
 * stack. NULL when the heap has no room. */
#define POST_WR 8
#define POST_SGE 16
static void *post_buf(void *stack, size_t fits, size_t n, size_t size)
{
    if (n <= fits) return stack;
    return n > SIZE_MAX / size ? NULL : malloc(n * size);
}

/* Requests and scatter entries in a chain. */
#define CHAIN_COUNT(wr, nw, ns) do { \
        (nw) = 0, (ns) = 0; \
        for (__typeof__(wr) w_ = (wr); w_; w_ = w_->next) (nw)++, (ns) += w_->num_sge > 0 ? (size_t)w_->num_sge : 0; \
    } while (0)

static int w_post_send(struct ibv_qp *qp, struct ibv_send_wr *wr, struct ibv_send_wr **bad)
{
    NOCANCEL;
    struct vqp *q = (struct vqp *)qp;
    enter();
    int r;
    if (!__atomic_load_n(&translated, __ATOMIC_RELAXED)) {
        r = q->real->context->ops.post_send(q->real, wr, bad);
    } else {
        /* Copy the chain with real keys; NCCL's stays as it wrote it. A copy
         * that cannot be made refuses the whole post, as a provider with no
         * room does (ENOMEM, bad_wr at the first request): nothing is posted. */
        size_t nw, ns;
        CHAIN_COUNT(wr, nw, ns);
        struct ibv_send_wr cw_stack[POST_WR];
        struct ibv_sge cs_stack[POST_SGE];
        struct ibv_send_wr *cw = post_buf(cw_stack, POST_WR, nw, sizeof(*cw));
        struct ibv_sge *cs = post_buf(cs_stack, POST_SGE, ns, sizeof(*cs));
        if (!cw || !cs) {
            if (cw != cw_stack) free(cw);
            if (cs != cs_stack) free(cs);
            *bad = wr;
            leave();
            return ENOMEM;
        }
        struct rport *rp = q->remote >= 0 ? &rports[q->remote] : NULL;
        size_t i = 0, s = 0;
        for (struct ibv_send_wr *w = wr; w; w = w->next, i++) {
            cw[i] = *w;
            cw[i].next = w->next ? &cw[i + 1] : NULL;
            cw[i].sg_list = &cs[s];
            for (int j = 0; j < w->num_sge; j++, s++) {
                cs[s] = w->sg_list[j];
                if (!(w->send_flags & IBV_SEND_INLINE)) cs[s].lkey = lkey_of(q->pd->c, cs[s].lkey);
            }
            uint32_t k;
            if (rp && (w->opcode == IBV_WR_RDMA_WRITE || w->opcode == IBV_WR_RDMA_WRITE_WITH_IMM ||
                       w->opcode == IBV_WR_RDMA_READ) && !map_get(&rp->keys, w->wr.rdma.rkey, &k))
                cw[i].wr.rdma.rkey = k;
            else if (rp && (w->opcode == IBV_WR_ATOMIC_CMP_AND_SWP || w->opcode == IBV_WR_ATOMIC_FETCH_AND_ADD) &&
                     !map_get(&rp->keys, w->wr.atomic.rkey, &k))
                cw[i].wr.atomic.rkey = k;
        }
        struct ibv_send_wr *cb = NULL;
        r = q->real->context->ops.post_send(q->real, nw ? cw : NULL, &cb);
        if (r && cb) { struct ibv_send_wr *w = wr; for (struct ibv_send_wr *x = cw; x != cb; x = x->next) w = w->next; *bad = w; }
        if (cw != cw_stack) free(cw);
        if (cs != cs_stack) free(cs);
    }
    leave();
    return r;
}

static int w_post_recv(struct ibv_qp *qp, struct ibv_recv_wr *wr, struct ibv_recv_wr **bad)
{
    NOCANCEL;
    struct vqp *q = (struct vqp *)qp;
    enter();
    int tr = __atomic_load_n(&translated, __ATOMIC_RELAXED);
    size_t nr, ns;
    CHAIN_COUNT(wr, nr, ns);
    /* What the post needs is allocated before anything is recorded or
     * posted: when it cannot be, the whole post is refused as a provider
     * with no room refuses one (ENOMEM, bad_wr at the first request). */
    struct ibv_recv_wr cw_stack[POST_WR], *cw = cw_stack;
    struct ibv_sge cs_stack[POST_SGE], *cs = cs_stack;
    if (tr) cw = post_buf(cw_stack, POST_WR, nr, sizeof(*cw)), cs = post_buf(cs_stack, POST_SGE, ns, sizeof(*cs));
    /* Recorded before posting (the completion may come first): receives a
     * suspend finds outstanding are posted again after it. rmu is held
     * until the rejected ones are dropped (see recv_done).
     *
     * Invariant 12 (no lock across a driver call without a timeout) holds:
     * ibv_post_recv(3) never blocks. A provider's post writes the requests
     * to the receive queue and rings the doorbell, or refuses them at once
     * (ENOMEM when the queue is full); the provider holds its own queue
     * lock only for such short sections, never across a wait. Nothing
     * else under rmu here can block: no log write (recv_add returns what
     * to log), no allocation beyond the record growth. So a poll that
     * finds a receive completion waits for at most one post. */
    uint64_t first = 0;
    int wide = 0;
    pthread_mutex_lock(&q->rmu);
    if (!cw || !cs || recv_add(q, wr, nr, &first)) {
        pthread_mutex_unlock(&q->rmu);
        if (cw != cw_stack) free(cw);
        if (cs != cs_stack) free(cs);
        *bad = wr;
        leave();
        return ENOMEM;
    }
    int r;
    if (!tr) {
        r = q->real->context->ops.post_recv(q->real, wr, bad);
    } else {
        size_t i = 0, s = 0;
        for (struct ibv_recv_wr *w = wr; w; w = w->next, i++) {
            cw[i] = *w;
            cw[i].next = w->next ? &cw[i + 1] : NULL;
            cw[i].sg_list = &cs[s];
            for (int j = 0; j < w->num_sge; j++, s++) cs[s] = w->sg_list[j], cs[s].lkey = lkey_of(q->pd->c, cs[s].lkey);
        }
        struct ibv_recv_wr *cb = NULL;
        r = q->real->context->ops.post_recv(q->real, nr ? cw : NULL, &cb);
        if (r && cb) { struct ibv_recv_wr *w = wr; for (struct ibv_recv_wr *x = cw; x != cb; x = x->next) w = w->next; *bad = w; }
        if (cw != cw_stack) free(cw);
        if (cs != cs_stack) free(cs);
    }
    if (r) {
        size_t k = 0;
        for (struct ibv_recv_wr *w = *bad; w; w = w->next) k++;
        if (k > nr) k = nr;
        recv_drop(q, first + nr - k, k);
    }
    wide = recv_wide(wr, r ? *bad : NULL);
    pthread_mutex_unlock(&q->rmu);
    if (wide)
        logf_("queue pair %u: a receive with %d scatter entries (kept: %d): this process cannot be checkpointed",
              q->v.qp_num, wide, RECV_SGE);
    leave();
    return r;
}

/* A completion polled from a real queue: 1 if it is a fence write of this
 * library's (counted off its queue pair; never NCCL's), else 0 after the
 * receive it completes is retired. A failed completion's opcode is not
 * defined (ibv_poll_cq(3)): which receive, if any, it ends is unknown, so
 * its queue pair is marked and the process is not checkpointed while it
 * lives (NCCL tears such a connection down). */
static int seen_wc(struct vcq *cq, const struct ibv_wc *w)
{
    struct vqp *q = qp_by_real_num(cq->c, w->qp_num);
    if (w->wr_id == MARKER && q && __atomic_load_n(&q->markers, __ATOMIC_SEQ_CST) > 0) {
        if (w->status != IBV_WC_SUCCESS) __atomic_store_n(&q->failed, 1, __ATOMIC_SEQ_CST);
        __atomic_sub_fetch(&q->markers, 1, __ATOMIC_SEQ_CST);
        return 1;
    }
    if (w->status != IBV_WC_SUCCESS) {
        if (q && !__atomic_exchange_n(&q->failed, 1, __ATOMIC_SEQ_CST))
            logf_("queue pair %u: completion status %d: this process cannot be checkpointed while it lives",
                  q->v.qp_num, w->status);
    } else if ((w->opcode & IBV_WC_RECV) && q) {
        recv_done(q, w->wr_id);
    }
    return 0;
}

/* Completions for NCCL: first those a suspend polled, then the real ones,
 * with NCCL's queue pair numbers, less the fence writes. */
static int w_poll_cq(struct ibv_cq *cq, int n, struct ibv_wc *wc)
{
    NOCANCEL;
    struct vcq *q = (struct vcq *)cq;
    enter();
    int got = 0;
    /* Several callers can poll this CQ. Reserve distinct ranges before
     * copying. The gate keeps the array and its end fixed until every
     * poll has left, so only the remaining count needs an atomic update. */
    int left = __atomic_load_n(&q->n_held, __ATOMIC_RELAXED);
    while (left && n > 0) {
        int take = left < n ? left : n;
        if (!__atomic_compare_exchange_n(&q->n_held, &left, left - take, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            continue;
        memcpy(wc, q->held + (q->held_end - left), take * sizeof(*wc));
        got = take;
        break;
    }
    while (got < n) {
        int r = q->real->context->ops.poll_cq(q->real, n - got, wc + got);
        if (r < 0) { leave(); return got ? got : r; }
        if (!r) break;
        int k = got;
        for (int i = got; i < got + r; i++) {
            uint32_t v;
            if (seen_wc(q, &wc[i])) continue;
            if (!map_get(&q->c->qpn_v, wc[i].qp_num, &v)) wc[i].qp_num = v;
            wc[k++] = wc[i];
        }
        if (k == got + r) { got = k; break; }
        got = k;  /* fence writes left out: poll again for the room they took */
    }
    leave();
    return got;
}

/* ── suspend and restore ──────────────────────────────────────────────── */

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

/* Room for k more completions kept for NCCL: 0, or -1 if out of memory.
 * Made before they are polled: one polled and not kept is lost for good. */
static int held_room(struct vcq *q, int k)
{
    /* The gate is closed and polls have drained. Compact the unclaimed
     * suffix once before appending any more provider completions. */
    if (q->held_end != q->n_held) {
        if (q->n_held) memmove(q->held, q->held + (q->held_end - q->n_held), q->n_held * sizeof(*q->held));
        q->held_end = q->n_held;
    }
    if (k <= q->cap_held - q->n_held) return 0;
    int cap = q->cap_held ? q->cap_held : 16;
    while (cap - q->n_held < k) {
        if (cap > INT_MAX / 2) return -1;
        cap *= 2;
    }
    struct ibv_wc *t = realloc(q->held, cap * sizeof(*q->held));
    if (!t) return -1;
    q->held = t, q->cap_held = cap;
    return 0;
}

static void hold_wc(struct vcq *q, const struct ibv_wc *w)
{
    q->held[q->held_end++] = *w;  /* held_room made room */
    q->n_held++;
}

static int untracked(char *reply, size_t n);

/* Every send posted before the suspend completes before the queue pair is
 * destroyed: a signaled zero-length write behind them (mark) completes
 * after them. Completions polled here are kept for NCCL. A fence write is
 * counted on its queue pair from its post to its completion, here or in a
 * later poll (after a fence that failed part way): NCCL never sees one. */
static int fence(char *reply, size_t n, int mark)
{
    int want = 0;
    for (int i = 0; i < n_qps; i++) qps[i]->fence_wait = 0;
    for (int i = 0; mark && i < n_qps; i++) {
        struct vqp *q = qps[i];
        if (getenv("NVSNAP_IBV_DEBUG")) {
            struct ibv_qp_attr qa;
            struct ibv_qp_init_attr qi;
            int qr = R.query_qp(q->real, &qa, IBV_QP_STATE | IBV_QP_CAP, &qi);
            logf_("fence: qp %u (real %u) state seen %d real %d (rc %d) max_send_wr %u access %#x dest %u",
                  q->v.qp_num, q->real->qp_num, q->v.state, qr ? -1 : (int)qa.qp_state, qr,
                  q->init.cap.max_send_wr, q->attr[0].qp_access_flags, q->attr[1].dest_qp_num);
        }
        if (q->v.state != IBV_QPS_RTS) continue;
        /* The peer must allow the fence's operation: NCCL's data queue
         * pairs allow remote writes, its GPU flush queue pair (connected
         * to itself) only remote reads. A zero-length one touches no
         * memory and needs no key. */
        int acc = q->mask[0] & IBV_QP_ACCESS_FLAGS ? q->attr[0].qp_access_flags : 0;
        if (!(acc & (IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ))) continue;
        struct ibv_send_wr w = { .wr_id = MARKER, .send_flags = IBV_SEND_SIGNALED,
                                 .opcode = acc & IBV_ACCESS_REMOTE_WRITE ? IBV_WR_RDMA_WRITE : IBV_WR_RDMA_READ }, *b;
        int e = q->real->context->ops.post_send(q->real, &w, &b);
        if (e) {
            snprintf(reply, n, "err fence write on queue pair %u: %s", q->v.qp_num, strerror(e > 0 ? e : errno));
            return -1;
        }
        __atomic_add_fetch(&q->markers, 1, __ATOMIC_SEQ_CST);
        q->fence_wait = 1;
        want++;
    }
    /* Then until no completion queue has anything left: a completion still
     * in a queue when it is destroyed never reaches NCCL. */
    double t0 = now_s();
    for (int last = 0; !last;) {
        last = want == 0;  /* the fences are in: passes until one finds nothing */
        for (int i = 0; i < n_cqs; i++) {
            struct ibv_wc wc[16];
            if (held_room(cqs[i], 16)) {
                snprintf(reply, n, "err out of memory keeping NCCL's completions");
                return -1;
            }
            int r = cqs[i]->real->context->ops.poll_cq(cqs[i]->real, 16, wc);
            if (r != 0) last = 0;
            /* A poll consumed the whole batch. Retire receives, keep every
             * application completion and account for all markers even if
             * the first marker failed. */
            int marker_error = 0;
            for (int j = 0; j < r; j++) {
                struct vqp *q = qp_by_real_num(cqs[i]->c, wc[j].qp_num);
                if (wc[j].status != IBV_WC_SUCCESS && getenv("NVSNAP_IBV_DEBUG"))
                    logf_("fence: completion wr_id %#llx qp %u status %d vendor_err %#x opcode %d",
                          (unsigned long long)wc[j].wr_id, wc[j].qp_num, wc[j].status, wc[j].vendor_err, wc[j].opcode);
                if (seen_wc(cqs[i], &wc[j])) {
                    if (wc[j].status != IBV_WC_SUCCESS && !marker_error) {
                        snprintf(reply, n, "err fence on queue pair %u: completion status %d", q->v.qp_num,
                                 wc[j].status);
                        marker_error = 1;
                    }
                    if (q->fence_wait && !__atomic_load_n(&q->markers, __ATOMIC_SEQ_CST)) q->fence_wait = 0, want--;
                    continue;
                }
                uint32_t v;
                if (!map_get(&cqs[i]->c->qpn_v, wc[j].qp_num, &v)) wc[j].qp_num = v;
                hold_wc(cqs[i], &wc[j]);
            }
            if (marker_error) return -1;
        }
        if (now_s() - t0 > 5) {
            snprintf(reply, n, "err %d queue pair(s) did not finish their sends in 5 s%s", want,
                     want ? "" : " (completions kept coming)");
            return -1;
        }
    }
    /* A failed application completion can first appear in this drain,
     * even after quiesce fenced the sends. Its opcode cannot tell us
     * which receive to retire. Never replay that queue pair. */
    return untracked(reply, n);
}

/* Let NCCL's calls go, unless they are held for good (G_DOOM): decided and
 * done in one compare-and-swap, so a doom that comes at any point before
 * it wins, and one that comes after holds the calls again. */
static int needs_connect(const struct vqp *q);
static void reopen(void)
{
    /* As nvsnap_ibv_open: while a re-created queue pair still needs RTR or
     * RTS, NCCL's calls stay held (a failed fence, a stop_calls timeout or
     * a release refused before the remap finished), and every record stays
     * for the retry. Else this restore's connect is done: forget them.
     * Callers do not hold omu. */
    omu_lock();
    int pending = 0;
    for (int i = 0; i < n_qps; i++) pending += needs_connect(qps[i]);
    for (int i = 0; i < n_qps && !pending; i++) qps[i]->rtr.set = 0;
    omu_unlock_log();
    if (pending) {
        logf_("%d queue pair(s) not reconnected yet: NCCL's calls stay held", pending);
        return;
    }
    pthread_mutex_lock(&gmu);
    int s = __atomic_load_n(&suspended, __ATOMIC_SEQ_CST);
    while (s && !(s & G_DOOM) &&
           !__atomic_compare_exchange_n(&suspended, &s, 0, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST)) {}
    pthread_cond_broadcast(&gcv);
    pthread_mutex_unlock(&gmu);
}

/* Set by nvsnap_ibv_fence, cleared when NCCL's verbs open again. */
static int fenced;

/* Hold NCCL's calls for good (G_DOOM), when a release refuses after a
 * fence that succeeded. Every rank fenced, so the others may be destroying
 * their queue pairs now, and a rollback does not re-create this rank's (it
 * released nothing): its queue pairs would keep targeting peers that are
 * gone. NCCL's verbs calls then stay held, whatever asks to open them, and
 * the process must be replaced (gpushare refuses to let it run again:
 * nvsnap_ibv_doomed). Takes no lock. 1 the first time. */
static int doom(void)
{
    return !(__atomic_fetch_or(&suspended, G_HELD | G_DOOM, __ATOMIC_SEQ_CST) & G_DOOM);
}

static int doomed(void) { return __atomic_load_n(&suspended, __ATOMIC_SEQ_CST) & G_DOOM; }

/* A release refused: let NCCL's calls run again, unless it had been fenced. */
static void release_refused(void)
{
    if (!fenced) {
        reopen();
        return;
    }
    if (doom())
        logf_("release refused after the fence: NCCL's verbs calls stay held for good (its peers may be releasing); "
              "the process cannot run again");
}

/* Test hook: runs in nvsnap_ibv_open between its check of the doomed state
 * and its decision to let NCCL's calls go (the host tests define it before
 * including this file). Nothing in a build of the library. */
#ifndef NVSNAP_IBV_OPEN_HOOK
#define NVSNAP_IBV_OPEN_HOOK() do {} while (0)
#endif

/* Test hook: runs in each round of stop_calls' wait for calls in progress
 * (the host tests define it before including this file). Nothing in a
 * build of the library. */
#ifndef NVSNAP_IBV_WAITING_HOOK
#define NVSNAP_IBV_WAITING_HOOK() do {} while (0)
#endif

static void refuse_unsupported(char *reply, size_t n)
{
    if (__atomic_load_n(&oom, __ATOMIC_SEQ_CST))
        snprintf(reply, n, "err not capturable: shim_oom (out of memory recording NCCL's verbs objects)");
    else
        snprintf(reply, n, "err NCCL uses a verbs object this library cannot re-create (see the log)");
}

/* Stop NCCL's verbs calls and wait for those in progress, without omu: a
 * call in progress may need it to finish (see suspended). */
static int stop_calls(char *reply, size_t n)
{
    if (__atomic_load_n(&unsupported, __ATOMIC_SEQ_CST)) {
        refuse_unsupported(reply, n);
        return -1;
    }
    __atomic_fetch_or(&suspended, G_HELD, __ATOMIC_SEQ_CST);
    omu_lock();
    for (int i = 0; i < n_ctxs; i++) { uint64_t one = 1; ssize_t __attribute__((unused)) w = write(ctxs[i]->wake, &one, sizeof(one)); }
    omu_unlock_log();
    double t0 = now_s();
    while (__atomic_load_n(&inflight, __ATOMIC_SEQ_CST)) {
        NVSNAP_IBV_WAITING_HOOK();
        if (now_s() - t0 > 2) {
            /* After a fence the calls stay held: the caller decides
             * (release_refused), and a peer may be releasing. */
            if (!fenced) reopen();
            snprintf(reply, n, "err a verbs call did not return in 2 s");
            return -1;
        }
        usleep(1000);
    }
    return 0;
}

/* Queue pairs whose state this library cannot save (omu held, after
 * stop_calls): one with a failed completion (see seen_wc), one it could
 * not track, or one whose address could not be read at RTR; or an object it cannot re-create, recorded by a call that was
 * already in progress when stop_calls checked (a receive with too many
 * scatter entries, kept cut short). */
static int untracked(char *reply, size_t n)
{
    if (__atomic_load_n(&unsupported, __ATOMIC_SEQ_CST)) {
        refuse_unsupported(reply, n);
        return -1;
    }
    for (int i = 0; i < n_qps; i++) {
        if (__atomic_load_n(&qps[i]->failed, __ATOMIC_SEQ_CST) || qps[i]->slot < 0) {
            snprintf(reply, n, "err queue pair %u %s: its outstanding receives are not known", qps[i]->v.qp_num,
                     qps[i]->slot < 0 ? "is not tracked (too many created)" : "had a failed completion");
            return -1;
        }
        if (__atomic_load_n(&qps[i]->no_addr, __ATOMIC_SEQ_CST)) {
            snprintf(reply, n, "err queue pair %u: its port or port address could not be read when it was set up",
                     qps[i]->v.qp_num);
            return -1;
        }
        if (__atomic_load_n(&qps[i]->path_moved, __ATOMIC_SEQ_CST)) {
            snprintf(reply, n, "err queue pair %u: it has an alternate path, or its port was set after INIT: only the "
                     "port set at INIT is tracked", qps[i]->v.qp_num);
            return -1;
        }
    }
    return 0;
}

/* gpushare "quiesce": once the GPU work has drained, every send NCCL
 * posted completes (see fence), while every peer, on every node, still has
 * its queue pairs: no node releases before all have quiesced. NCCL's
 * verbs calls stay held until "release": a send posted after the fence
 * might not complete before release destroys its queue pair (NCCL's proxy
 * can post the last write of a send whose kernel has finished). Held, it
 * is posted after the restore, on the new queue pair. Whatever lets the
 * process run again without a release calls nvsnap_ibv_open. */
static int foreign_files(char *reply, size_t n);
EXPORT int nvsnap_ibv_fence(char *reply, size_t n)
{
    NOCANCEL;
    if (doomed()) {
        snprintf(reply, n, "err a release refused after the fence: NCCL's verbs calls stay held");
        return -1;
    }
    int r = stop_calls(reply, n);
    if (r < 0) return r;
    omu_lock();
    r = untracked(reply, n);
    /* "release" refuses on these (foreign_files), and after a fence a
     * refused release holds NCCL's calls for good: refuse here instead,
     * where the calls open again (invariants 7, 9). */
    if (r == 0) r = foreign_files(reply, n);
    if (r == 0) r = fence(reply, n, 1);
    __atomic_store_n(&fenced, r == 0, __ATOMIC_SEQ_CST);
    omu_unlock_log();
    if (r < 0) reopen();
    return r;
}

/* Closing NCCL's devices closes the files at their numbers (rdma-core
 * closes cmd_fd and async_fd): refuse, before anything is destroyed, when
 * a number is not NCCL's file any more, or cannot be told (omu held;
 * invariants 8, 9). */
static int foreign_files(char *reply, size_t n)
{
    int bad = 0;
    for (int i = 0; i < n_ctxs; i++) {
        struct vctx *c = ctxs[i];
        int fd[2] = { c->real ? c->real->cmd_fd : -1, c->real ? c->real->async_fd : -1 };
        for (int j = 0; j < 2; j++) bad += fd[j] >= 0 && !pin_ours(c, j) && !by_number(c, j);
    }
    if (bad)
        snprintf(reply, n, "err %d of NCCL's RDMA file number(s) are not NCCL's file any more, or cannot be told "
                 "(closed and reused behind NCCL's verbs library, or kcmp denied): nothing released", bad);
    else if (__atomic_load_n(&tainted, __ATOMIC_SEQ_CST))
        snprintf(reply, n, "err fd-identity-unavailable: NCCL's RDMA files were replaced behind its verbs library "
                 "once: this process is never captured (nothing released)");
    if (bad) __atomic_store_n(&tainted, 1, __ATOMIC_SEQ_CST);
    return bad || __atomic_load_n(&tainted, __ATOMIC_SEQ_CST) ? -1 : 0;
}

/* Destroy every real object (gpushare "release", after quiesce). After
 * nvsnap_ibv_fence only the completions that arrived since are collected:
 * a fence now could wait on a peer another node has already released, and
 * NCCL has posted nothing since (its calls stayed held). */
EXPORT int nvsnap_ibv_suspend(char *reply, size_t n)
{
    NOCANCEL;
    if (stop_calls(reply, n) < 0) {
        release_refused();
        return -1;
    }
    /* The provider's destroy waits for every event of the object to be
     * acknowledged: give NCCL's event thread the time it takes. */
    double t0 = now_s();
    int ua;
    while ((ua = unacked_count()) && now_s() - t0 < 2) usleep(1000);
    if (ua) {
        release_refused();
        snprintf(reply, n, "err NCCL has not acknowledged %d async event(s) of a queue pair or completion queue", ua);
        return -1;
    }
    topo_syms();  /* before omu: a lookup takes the loader lock */
    omu_lock();
    if (untracked(reply, n) < 0 || foreign_files(reply, n) < 0 || fence(reply, n, !fenced) < 0) {
        omu_unlock_log();
        release_refused();
        return -1;
    }
    __atomic_store_n(&fenced, 0, __ATOMIC_SEQ_CST);
    __atomic_store_n(&released, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < n_ctxs; i++)
        for (int k = 0; k < ctxs[i]->n_gids; k++) ctxs[i]->gids[k].stale = 1;
    int bad = 0, unclosed = 0, nd = 0;
    struct ibv_device **l = R.get_device_list(&nd);
    cap_gpus = -1;
    n_cap_devs = l ? dev_order(l, nd, cap_devs, &cap_basis, &cap_gpus, 0) : 0;
    if (l) R.free_device_list(l);
    for (int i = 0; i < n_qps; i++) if (R.destroy_qp(qps[i]->real)) bad++; else qps[i]->real = NULL;
    for (int i = 0; i < n_cqs; i++) if (R.destroy_cq(cqs[i]->real)) bad++; else cqs[i]->real = NULL;
    for (int i = 0; i < n_mrs; i++) if (R.dereg_mr(mrs[i]->real)) bad++; else mrs[i]->real = NULL;
    for (int i = 0; i < n_pds; i++) if (R.dealloc_pd(pds[i]->real)) bad++; else pds[i]->real = NULL;
    for (int i = 0; i < n_ctxs; i++) {
        struct ibv_device_attr da;
        memcpy(ctxs[i]->cap, ctxs[i]->cur, sizeof(ctxs[i]->cap));
        ctxs[i]->cap_nports = query_dev(ctxs[i]->real, &da) ? -1 : da.phys_port_cnt;
    }
    for (int i = 0; i < n_ctxs; i++) {
        /* the keeper drops its references only to files that closed (a
         * device still open keeps them, so they are still told as NCCL's) */
        struct ibv_context was = { .cmd_fd = -1, .async_fd = -1 };
        if (ctxs[i]->real) was.cmd_fd = ctxs[i]->real->cmd_fd, was.async_fd = ctxs[i]->real->async_fd;
        struct ibv_context pw = pins_of(ctxs[i]);
        if (pw.cmd_fd >= 0 || pw.async_fd >= 0) keep_files_later(&pw, 0);  /* unpin_files closes them */
        if (unpin_files(ctxs[i]), R.close_device(ctxs[i]->real)) bad++, unclosed++;
        else {
            if (ctxs[i]->real) keep_files_later(&was, 0);
            ctxs[i]->real = NULL, __atomic_add_fetch(&ctxs[i]->gen, 1, __ATOMIC_SEQ_CST);
        }
    }
    /* An object whose destroy failed went with its device when the device
     * closed (the kernel destroys what is left of a closed device): its
     * handle is stale. Forget it, so the restore creates it again with the
     * rest. Kept, a queue pair would be skipped by the restore and by
     * "connect", and go on targeting its peer's old number while the peer
     * is created again. The provider's memory for it is leaked. */
    for (int i = 0; bad && i < n_qps; i++) if (qps[i]->real && !qps[i]->pd->c->real) qps[i]->real = NULL;
    for (int i = 0; bad && i < n_cqs; i++) if (cqs[i]->real && !cqs[i]->c->real) cqs[i]->real = NULL;
    for (int i = 0; bad && i < n_mrs; i++) if (mrs[i]->real && !mrs[i]->pd->c->real) mrs[i]->real = NULL;
    for (int i = 0; bad && i < n_pds; i++) if (pds[i]->real && !pds[i]->c->real) pds[i]->real = NULL;
    int nq = n_qps, nm = n_mrs, nc = n_ctxs;
    omu_unlock_log();
    keep_files_run();
    /* A device that would not close keeps its handle (a restore skips it)
     * after its objects went: NCCL's verbs cannot run on it again, nor
     * can it be released again. Fail closed: held for good, the process
     * is replaced (invariant 5; see doom). */
    if (unclosed && doom())
        logf_("release: %d RDMA device(s) did not close after their objects were destroyed: NCCL's verbs calls stay "
              "held for good; the process cannot run again", unclosed);
    if (bad) { snprintf(reply, n, "err %d verbs object(s) could not be destroyed", bad); return -1; }
    snprintf(reply, n, "ok released %d device(s), %d queue pair(s), %d memory registration(s)", nc, nq, nm);
    return 0;
}

/* The CUDA calls a dma-buf registration needs, from the process's libcuda. */
static CUresult (*cu_get_handle)(void *, CUdeviceptr, size_t, CUmemRangeHandleType, unsigned long long);
static CUresult (*cu_ptr_attr)(void *, CUpointer_attribute, CUdeviceptr);
static CUresult (*cu_push)(CUcontext), (*cu_pop)(CUcontext *);
static CUresult (*cu_dev_get)(CUdevice *, int), (*cu_retain)(CUcontext *, CUdevice), (*cu_release)(CUdevice);

static int dmabuf_fd(uint64_t base, size_t size)
{
    if (!cu_get_handle) {
        void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!cu) return -1;
        *(void **)&cu_get_handle = dlsym(cu, "cuMemGetHandleForAddressRange");
        *(void **)&cu_ptr_attr = dlsym(cu, "cuPointerGetAttribute");
        *(void **)&cu_push = dlsym(cu, "cuCtxPushCurrent_v2");
        *(void **)&cu_pop = dlsym(cu, "cuCtxPopCurrent_v2");
        *(void **)&cu_dev_get = dlsym(cu, "cuDeviceGet");
        *(void **)&cu_retain = dlsym(cu, "cuDevicePrimaryCtxRetain");
        *(void **)&cu_release = dlsym(cu, "cuDevicePrimaryCtxRelease_v2");
        if (!cu_get_handle || !cu_ptr_attr || !cu_push || !cu_pop || !cu_dev_get || !cu_retain || !cu_release) return -1;
    }
    /* The device's primary context: memory NCCL maps with cuMemMap
     * belongs to no context (the pointer's context attribute is NULL). */
    CUcontext ctx = NULL, old;
    CUdevice dev;
    int fd = -1, ord = -1;
    CUresult r = cu_ptr_attr(&ord, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, base);
    if (r == CUDA_SUCCESS && (r = cu_dev_get(&dev, ord)) == CUDA_SUCCESS && (r = cu_retain(&ctx, dev)) == CUDA_SUCCESS) {
        if ((r = cu_push(ctx)) == CUDA_SUCCESS) {
            if ((r = cu_get_handle(&fd, base, size, CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD, 0)) != CUDA_SUCCESS) fd = -1;
            cu_pop(&old);
        }
        cu_release(dev);
    }
    if (fd < 0) {
        static CUresult (*range)(CUdeviceptr *, size_t *, CUdeviceptr);
        void *cu = dlopen("libcuda.so.1", RTLD_NOW | RTLD_NOLOAD);
        if (!range && cu) *(void **)&range = dlsym(cu, "cuMemGetAddressRange_v2");
        CUdeviceptr b = 0;
        size_t sz = 0;
        CUresult rr = range ? range(&b, &sz, base) : (CUresult)-1;
        logq("dma-buf of %#llx+%zu: CUDA error %d (device %d; allocation %d: %#llx+%zu)",
              (unsigned long long)base, size, r, ord, rr, (unsigned long long)b, sz);
    }
    return fd;
}

/* Does a queue pair of c use GID g (its port, and its RTR source index)? */
static int gid_used(struct vctx *c, const struct vgid *g)
{
    for (int i = 0; i < n_qps; i++) {
        struct vqp *q = qps[i];
        if (q->pd->c != c || !(q->mask[1] & IBV_QP_AV)) continue;
        int port = q->mask[0] & IBV_QP_PORT ? q->attr[0].port_num : 1;
        int idx = q->attr[1].ah_attr.is_global ? q->attr[1].ah_attr.grh.sgid_index : 0;
        if (port == g->port && idx == g->index) return 1;
    }
    return 0;
}

static struct ibv_device *find_dev(struct ibv_device **l, int nd, const char *name)
{
    for (int i = 0; i < nd; i++) if (!strcmp(R.get_device_name(l[i]), name)) return l[i];
    return NULL;
}

/* Where each closed device opens again: by name when every one is here,
 * else by position (see cap_devs). A position is identity only with
 * proof (invariant 9): the same device count, every captured device among
 * them, both orders by PCI address, and each position at the same place
 * relative to every GPU (rel). Else NULL with reply set: the pod starts
 * from the cache directory. */
static const char *reopen_name(struct vctx *c, const struct devname *now, int n_now, int by_pos, int basis, int gpus,
                               char *reply, size_t n)
{
    if (!by_pos) return c->cap;
    if (basis == ORDER_MANY || cap_basis == ORDER_MANY) {
        snprintf(reply, n, "err RDMA device %s is not here, and this process has more than %d RDMA devices: cannot "
                 "match it by position", c->cap, NVSNAP_IBV_MAX_DEVS);
        return NULL;
    }
    /* Another device count than at the release: the allocation changed,
     * or an enumeration missed some (before any order is compared). */
    if (n_now != n_cap_devs) {
        snprintf(reply, n, "err RDMA device %s is not here, and this process has %d RDMA device(s) where it had %d",
                 c->cap, n_now, n_cap_devs);
        return NULL;
    }
    if (basis == ORDER_NONE || cap_basis == ORDER_NONE) {
        snprintf(reply, n, "err RDMA device %s is not here, and the PCI order of this process's devices is not known "
                 "(sysfs gave some an address and not others): cannot match it by position", c->cap);
        return NULL;
    }
    /* A name order is not the NICs' order (mlx5_10 sorts before mlx5_9). */
    if (basis != ORDER_PCI || cap_basis != ORDER_PCI) {
        snprintf(reply, n, "err RDMA device %s is not here, and %s devices have no PCI address in sysfs: cannot "
                 "match it by position", c->cap, cap_basis != ORDER_PCI ? "the checkpoint's" : "this process's");
        return NULL;
    }
    if (gpus == -2) {
        snprintf(reply, n, "err RDMA device %s is not here, and this restore was not told the PCI bus IDs of this "
                 "process's GPUs now (nvsnap-gpu-suspend sends them with \"load\"; the driver here still reports the "
                 "captured GPUs'): cannot match it by position", c->cap);
        return NULL;
    }
    if (gpus < 0 || cap_gpus < 0) {
        snprintf(reply, n, "err RDMA device %s is not here, and the PCIe topology of %s GPUs and RDMA devices could "
                 "not be read: cannot match it by position", c->cap, cap_gpus < 0 ? "the checkpoint's" : "this process's");
        return NULL;
    }
    if (gpus != cap_gpus) {
        snprintf(reply, n, "err RDMA device %s is not here, and this process has %d GPU(s) where it had %d: cannot "
                 "match it by position", c->cap, gpus, cap_gpus);
        return NULL;
    }
    for (int p = 0; p < n_now; p++)
        if (memcmp(now[p].rel, cap_devs[p].rel, (size_t)gpus)) {
            snprintf(reply, n, "err RDMA device %s is not here, and %s does not sit relative to the GPUs as %s did "
                     "(PCIe topology): cannot match it by position", c->cap, now[p].name, cap_devs[p].name);
            return NULL;
        }
    for (int p = 0; p < n_cap_devs; p++)
        if (!strcmp(cap_devs[p].name, c->cap)) return now[p].name;
    snprintf(reply, n, "err RDMA device %s is not here, and it was not among this process's devices at the release",
             c->cap);
    return NULL;
}

/* Does a queue pair of c use port (as NCCL moved it to INIT)? */
static int port_used(struct vctx *c, uint8_t port)
{
    for (int i = 0; i < n_qps; i++)
        if (qps[i]->pd->c == c && (qps[i]->mask[0] & IBV_QP_PORT) && qps[i]->attr[0].port_num == port) return 1;
    return 0;
}

/* The ports of a device a restore attempt opened, checked by that attempt
 * (an attempt that fails closes what it opened: a retry opens and checks
 * it again). Each port a queue pair uses gets one ibv_query_port on the
 * context held, and all that is published for it comes from that one
 * answer: ACTIVE, the link layer recorded when it was first used (at the
 * queue pair's INIT, or when NCCL queried it; every used port has that
 * record: the INIT reads it, or its queue pair refuses the capture,
 * no_addr), and the LID then stored. A used port that cannot be queried
 * refuses; ports no queue pair uses are not queried (nothing of theirs is
 * published). Matched by position, the device must also have the port
 * count recorded at the release. 0 when it passes. */
static int ports_check(struct vctx *c, int by_pos, char *reply, size_t n)
{
    struct ibv_device_attr da;
    if (by_pos && (c->cap_nports < 0 || query_dev(c->real, &da) || da.phys_port_cnt != c->cap_nports)) {
        snprintf(reply, n, "err RDMA device %s in place of %s: not the same port count (%d at the release): cannot "
                 "match it by position", c->cur, c->cap, c->cap_nports);
        return -1;
    }
    for (int k = 0; k < c->n_ports; k++) {
        struct ibv_port_attr pa;
        struct vport *pt = &c->ports[k];
        if (!port_used(c, pt->port)) continue;
        int qe = R.query_port(c->real, pt->port, (struct _compat_ibv_port_attr *)&pa);
        if (qe) {
            snprintf(reply, n, "err %s port %d: query_port: %s", c->cur, pt->port, strerror(qe > 0 ? qe : errno));
            return -1;
        }
        if (pa.state != IBV_PORT_ACTIVE || pa.link_layer != pt->link_layer) {
            const char *why = pa.state != IBV_PORT_ACTIVE ? "not ACTIVE" : "another link layer";
            if (by_pos)
                snprintf(reply, n, "err RDMA device %s port %d in place of %s: %s: cannot match it by position", c->cur,
                         pt->port, c->cap, why);
            else
                snprintf(reply, n, "err %s port %d: %s", c->cur, pt->port,
                         pa.state != IBV_PORT_ACTIVE ? "not ACTIVE" : "another link layer than when NCCL first used it");
            return -1;
        }
        pt->cur_lid = pa.lid;
    }
    return 0;
}

/* After the restore the same GID index may hold another kind of address,
 * or the same address with another RoCE version: use the index on the new
 * port that holds the same kind (IPv4, link-local, or other IPv6 / IB) with
 * the same type (IB, RoCE v1 or v2) as the old one did, the old index first.
 * An entry whose type was not known when NCCL read it matches none. */
static int gid_kind(const union ibv_gid *g)
{
    static const uint8_t v4[12] = { 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xff, 0xff };
    if (!memcmp(g->raw, v4, 12)) return 1;
    if (g->raw[0] == 0xfe && g->raw[1] == 0x80) return 2;
    return 3;
}

static int gid_like(struct vctx *c, const struct vgid *g, int i, union ibv_gid *x)
{
    return g->type >= 0 && !R.query_gid(c->real, g->port, i, x) && memcmp(x->raw, (uint8_t[16]){ 0 }, 16) &&
           gid_kind(x) == gid_kind(&g->old) && gid_type(c, g->port, i) == g->type;
}

static int pick_gid(struct vctx *c, struct vgid *g)
{
    union ibv_gid x;
    if (gid_like(c, g, g->index, &x)) {
        g->cur = x, g->cur_index = g->index, g->stale = 0;
        return 0;
    }
    for (int i = 0; i < 256; i++)
        if (gid_like(c, g, i, &x)) {
            g->cur = x, g->cur_index = i, g->stale = 0;
            return 0;
        }
    return -1;
}

static const char *gid_type_name(int t)
{
    return t == IBV_GID_TYPE_IB ? "IB" : t == IBV_GID_TYPE_ROCE_V1 ? "RoCE v1" : t == IBV_GID_TYPE_ROCE_V2 ? "RoCE v2" : "unknown";
}

/* What a restore attempt publishes for the device c holds comes from this
 * attempt: its used ports (ports_check, before the GIDs: an old LID must
 * never be published as the new one), then each GID a queue pair uses,
 * picked again. NCCL reads many GID entries to choose one (some empty);
 * only the ones a queue pair uses must exist again, and only those are
 * looked for (map and connect read no other). 0 when it passes. */
static int ctx_check(struct vctx *c, int by_pos, char *reply, size_t n)
{
    if (ports_check(c, by_pos, reply, n)) return -1;
    for (int k = 0; k < c->n_gids; k++)
        if (gid_used(c, &c->gids[k]) && pick_gid(c, &c->gids[k])) {
            struct vgid *g = &c->gids[k];
            if (g->type < 0)
                snprintf(reply, n, "err %s port %d: GID index %d: the provider did not report its type (IB, RoCE v1 or v2) "
                         "when NCCL read it (ibv_query_gid_ex, sysfs gid_attrs/types); cannot match it",
                         c->cur, g->port, g->index);
            else
                snprintf(reply, n, "err %s port %d: no GID of the address family and type (%s) index %d had",
                         c->cur, g->port, gid_type_name(g->type), g->index);
            return -1;
        }
    return 0;
}

/* Two captured devices are never one device now: their rails would share
 * a NIC. x and y (both holding a device, both captured, from two
 * devices) are on one when they hold one name, or one node GUID that is
 * not 0. */
static int same_nic(const struct vctx *x, const struct vctx *y)
{
    return !strcmp(x->cur, y->cur) || (x->guid && x->guid == y->guid);
}

/* The context other than c, captured from another device, that holds the
 * device named name now; NULL if none. */
static struct vctx *name_holder(const struct vctx *c, const char *name)
{
    for (int i = 0; i < n_ctxs; i++) {
        struct vctx *y = ctxs[i];
        if (y != c && y->real && y->cap[0] && strcmp(y->cap, c->cap) && !strcmp(y->cur, name)) return y;
    }
    return NULL;
}

/* Does a restore attempt create an object (mine, as in undo_attempt) on
 * c? */
static int recreates_on(const unsigned char *mine, const struct vctx *c)
{
    const unsigned char *mp = mine + n_ctxs, *mm = mp + n_pds, *mq = mm + n_mrs, *mk = mq + n_cqs;
    for (int i = 0; i < n_pds; i++) if (mp[i] && pds[i]->c == c) return 1;
    for (int i = 0; i < n_mrs; i++) if (mm[i] && mrs[i]->pd->c == c) return 1;
    for (int i = 0; i < n_cqs; i++) if (mq[i] && cqs[i]->c == c) return 1;
    for (int i = 0; i < n_qps; i++) if (mk[i] && qps[i]->pd->c == c) return 1;
    return 0;
}

/* Undo a restore attempt that failed or refused: destroy every object it
 * created (mine: one flag per context, then PD, MR, CQ and queue pair, in
 * that order) and close every device it opened, so that the next attempt
 * starts from what the release left. A destroy or close that fails leaves
 * an object this library no longer tracks: on a device the attempt did not
 * open, nothing ever takes it (a leak a retry would add to), and a device
 * whose close failed stays open. Either poisons the process (poisoned):
 * every later "load" refuses, and the pod starts from the cache directory.
 * The handle is forgotten all the same. The keys and queue pair numbers
 * mapped are left: the next attempt maps them again before any is read. */
static void undo_attempt(const unsigned char *mine)
{
    const unsigned char *mc = mine, *mp = mc + n_ctxs, *mm = mp + n_pds, *mq = mm + n_mrs, *mk = mq + n_cqs;
    for (int i = n_qps - 1; i >= 0; i--)
        if (mk[i] && qps[i]->real) {
            if (R.destroy_qp(qps[i]->real)) poisoned = 1, logq("undo: queue pair %u could not be destroyed", qps[i]->v.qp_num);
            qps[i]->real = NULL;
        }
    for (int i = n_cqs - 1; i >= 0; i--)
        if (mq[i] && cqs[i]->real) {
            if (R.destroy_cq(cqs[i]->real)) poisoned = 1, logq("undo: a completion queue could not be destroyed");
            cqs[i]->real = NULL;
        }
    for (int i = n_mrs - 1; i >= 0; i--)
        if (mm[i] && mrs[i]->real) {
            if (R.dereg_mr(mrs[i]->real))
                poisoned = 1, logq("undo: %p+%zu could not be deregistered", mrs[i]->v.addr, mrs[i]->v.length);
            mrs[i]->real = NULL;
        }
    for (int i = n_pds - 1; i >= 0; i--)
        if (mp[i] && pds[i]->real) {
            if (R.dealloc_pd(pds[i]->real)) poisoned = 1, logq("undo: a protection domain could not be freed");
            pds[i]->real = NULL;
        }
    for (int i = 0; i < n_ctxs; i++)
        if (mc[i] && ctxs[i]->real) {
            unpin_files(ctxs[i]);  /* before real's files are closed, as every close */
            if (R.close_device(ctxs[i]->real)) poisoned = 1, logq("undo: RDMA device %s could not be closed", ctxs[i]->cur);
            ctxs[i]->real = NULL;
            __atomic_add_fetch(&ctxs[i]->gen, 1, __ATOMIC_SEQ_CST);
        }
}

/* Create every object again (gpushare "load", after GPU memory is back):
 * devices by name, then protection domains, registrations, completion
 * queues and queue pairs, which go to INIT and get NCCL's outstanding
 * receives again. Peers' new numbers come with "connect". An attempt that
 * fails undoes all it did (undo_attempt), so that a retry ("load" again)
 * sets everything up from the start instead of taking any of it for done. */
EXPORT int nvsnap_ibv_restore(char *reply, size_t n)
{
    NOCANCEL;
    topo_syms();  /* before omu: a lookup takes the loader lock */
    omu_lock();
    /* An earlier attempt left objects it could not destroy (undo_attempt).
     * No release can follow (the objects stay released until a load
     * succeeds), so this holds for the process's life. */
    if (poisoned) {
        snprintf(reply, n, "err an earlier restore attempt could not destroy or close all it created (see the log): "
                 "this process's RDMA objects are not known, so no restore is tried again");
        omu_unlock_log();
        return -1;
    }
    int nd = 0, bad = 0, by_pos = 0, n_now = 0, opened = 0, moved = 0, omitted = 0, basis = ORDER_NONE, gpus = -1;
    char moves[256] = "";
    static struct devname now[NVSNAP_IBV_MAX_DEVS];
    struct ibv_device **l = n_ctxs ? R.get_device_list(&nd) : NULL;
    /* Attempts are atomic: one that fails or refuses undoes all it did
     * before it returns (undo_attempt), so each starts from what the release
     * left and runs the whole first-attempt path, open, identity, ports,
     * GIDs, the duplicate check. Nothing an earlier attempt opened is held.
     * mine marks what this attempt creates: every object without a real one
     * now. An object that has one was never closed (a context opened after
     * the last release, or one whose close the release could not do, with
     * whatever is left on it): this attempt neither checks nor undoes it. */
    unsigned char *mine = calloc((size_t)n_ctxs + n_pds + n_mrs + n_cqs + n_qps + 1, 1);
    if (!mine) {
        snprintf(reply, n, "err restore: out of memory");
        if (l) R.free_device_list(l);
        omu_unlock_log();
        return -1;
    }
    {
        unsigned char *m = mine;
        for (int i = 0; i < n_ctxs; i++) *m++ = !ctxs[i]->real;
        for (int i = 0; i < n_pds; i++) *m++ = !pds[i]->real;
        for (int i = 0; i < n_mrs; i++) *m++ = !mrs[i]->real;
        for (int i = 0; i < n_cqs; i++) *m++ = !cqs[i]->real;
        for (int i = 0; i < n_qps; i++) *m++ = !qps[i]->real;
    }
    /* One mapping for the attempt, from every captured device. A context
     * with no recorded name was opened after the last release (or before
     * the first) and never closed: nothing to restore, it neither chooses
     * the mapping nor is checked against it. */
    for (int i = 0; i < n_ctxs; i++) by_pos |= ctxs[i]->cap[0] && !(l && find_dev(l, nd, ctxs[i]->cap));
    if (by_pos && l) n_now = dev_order(l, nd, now, &basis, &gpus, 1);
    for (int i = 0; i < n_ctxs && !bad; i++) {
        struct vctx *c = ctxs[i];
        if (c->real) continue;
        const char *name = reopen_name(c, now, n_now, by_pos, basis, gpus, reply, n);
        if (!name) {
            bad = 1;
            break;
        }
        /* The name is copied whole or refused, never cut. */
        size_t len = strnlen(name, sizeof(c->cur));
        if (len == sizeof(c->cur)) {
            snprintf(reply, n, "err RDMA device %.*s...: its name is longer than %zu bytes", 32, name, sizeof(c->cur) - 1);
            bad = 1;
            break;
        }
        /* Never a device another rail holds: a context the release could
         * not close keeps its device (not reopened, so its name is still
         * here), and a position can resolve to it. */
        struct vctx *h = name_holder(c, name);
        if (h) {
            snprintf(reply, n, "err RDMA devices %s and %s are both on %s now (one device name): two rails on one NIC",
                     h->cap, c->cap, name);
            bad = 1;
            break;
        }
        struct ibv_device *d = l ? find_dev(l, nd, name) : NULL;
        if (!d || !(c->real = R.open_device(d))) {
            snprintf(reply, n, "err RDMA device %s is not here", name);
            bad = 1;
            break;
        }
        memcpy(c->cur, name, len);
        c->cur[len] = 0;
        read_guid(c);
        if (strcmp(name, c->cap))
            logq("RDMA device %s is not here: %s, at the same position among this process's devices, in its place", c->cap, name);
        pin_files(c);
        __atomic_add_fetch(&c->gen, 1, __ATOMIC_SEQ_CST);
        opened++;
        if (ctx_check(c, by_pos, reply, n)) bad = 1;
    }
    /* A device the attempt did not open (the release could not close it)
     * that gets objects again is checked as one it opened: what is
     * published for it comes from this attempt. One that gets nothing (a
     * rollback "load" after a refused release) is not. */
    for (int i = 0; i < n_ctxs && !bad; i++)
        if (!mine[i] && ctxs[i]->real && recreates_on(mine, ctxs[i]) && ctx_check(ctxs[i], 0, reply, n)) bad = 1;
    /* Two captured devices are never one device now (same_nic): checked
     * when this attempt opened one (a rollback "load" that reopened nothing
     * checks nothing). Each GUID was read when its device was opened
     * (read_guid), so the check makes no driver call; one that could not be
     * read refuses (the pod starts cold). A GUID of 0 (as some virtual
     * functions report) is known, and is compared by name only. */
    for (int i = 0; i < n_ctxs && !bad && opened; i++) {
        struct vctx *c = ctxs[i];
        if (c->real && c->cap[0] && c->guid_err) {
            snprintf(reply, n, "err RDMA device %s on %s: its node GUID cannot be read (ibv_query_device: %s): cannot "
                     "check that no other device NCCL used is on it", c->cap, c->cur, strerror(c->guid_err));
            bad = 1;
        }
    }
    for (int i = 0; i < n_ctxs && !bad && opened; i++)
        for (int j = i + 1; j < n_ctxs && !bad; j++) {
            struct vctx *x = ctxs[i], *y = ctxs[j];
            if (!x->real || !y->real || !x->cap[0] || !y->cap[0] || !strcmp(x->cap, y->cap)) continue;
            if (same_nic(x, y)) {
                snprintf(reply, n, "err RDMA devices %s and %s are both on %s now (%s): two rails on one NIC", x->cap,
                         y->cap, x->cur, strcmp(x->cur, y->cur) ? "one node GUID" : "one device name");
                bad = 1;
            }
        }
    if (l) R.free_device_list(l);
    for (int i = 0; i < n_pds && !bad; i++)
        if (!pds[i]->real && !(pds[i]->real = R.alloc_pd(pds[i]->c->real))) {
            snprintf(reply, n, "err alloc_pd: %s", strerror(errno));
            bad = 1;
        }
    for (int i = 0; i < n_ctxs; i++) map_clear(&ctxs[i]->lkeys);
    for (int i = 0; i < n_mrs && !bad; i++) {
        struct vmr *m = mrs[i];
        if (!m->real) {
            if (m->kind == MR_DMABUF) {
                int fd = dmabuf_fd(m->iova - m->dmabuf_off, m->dmabuf_size);
                m->real = fd < 0 ? NULL : R.reg_dmabuf_mr(m->pd->real, m->dmabuf_off, m->v.length, m->iova, fd, m->access);
                if (fd >= 0) close(fd);
            } else if (m->kind == MR_IOVA2) {
                m->real = R.reg_mr_iova2(m->pd->real, m->v.addr, m->v.length, m->iova, m->access);
            } else {
                m->real = R.reg_mr(m->pd->real, m->v.addr, m->v.length, m->access);
            }
            if (!m->real) {
                logq("register %p+%zu again (kind %d, dma-buf offset %llu of %zu): %s", m->v.addr, m->v.length, m->kind,
                      (unsigned long long)m->dmabuf_off, m->dmabuf_size, strerror(errno));
                snprintf(reply, n, "err register %p+%zu again: %s", m->v.addr, m->v.length, strerror(errno));
                bad = 1;
                break;
            }
        }
        if (map_put(&m->pd->c->lkeys, m->v.lkey, m->real->lkey)) {
            snprintf(reply, n, "err register %p+%zu again: out of memory for its key", m->v.addr, m->v.length);
            bad = 1;
        }
    }
    for (int i = 0; i < n_cqs && !bad; i++) {
        struct vcq *q = cqs[i];
        if (!q->real && !(q->real = R.create_cq(q->c->real, q->v.cqe, &q->v, NULL, q->comp_vector))) {
            snprintf(reply, n, "err create_cq: %s", strerror(errno));
            bad = 1;
        }
    }
    for (int i = 0; i < n_ctxs; i++) map_clear(&ctxs[i]->qpn_v), map_clear(&ctxs[i]->qpn_slot);
    for (int i = 0; i < n_qps && !bad; i++) {
        struct vqp *q = qps[i];
        if (!q->real) {
            struct ibv_qp_init_attr a = q->init;
            a.send_cq = ((struct vcq *)q->init.send_cq)->real;
            a.recv_cq = ((struct vcq *)q->init.recv_cq)->real;
            a.qp_context = &q->v;  /* as at ibv_create_qp */
            q->fresh = 1, q->rtr.set = 0;
            if (!(q->real = R.create_qp(q->pd->real, &a))) {
                snprintf(reply, n, "err create_qp: %s", strerror(errno));
                bad = 1;
                break;
            }
            if (q->mask[0] && (errno = R.modify_qp(q->real, &q->attr[0], q->mask[0]))) {
                snprintf(reply, n, "err queue pair %u to INIT: %s", q->v.qp_num, strerror(errno));
                bad = 1;
            }
            /* NCCL's receives still outstanding, with the real keys. */
            for (int k = 0; k < q->n_recvs && !bad; k++) {
                struct recv_rec *rr = &q->recvs[k];
                struct ibv_sge sg[RECV_SGE];
                for (int j = 0; j < rr->n; j++) sg[j] = rr->sg[j], sg[j].lkey = lkey_of(q->pd->c, sg[j].lkey);
                struct ibv_recv_wr w = { .wr_id = rr->wr_id, .sg_list = sg, .num_sge = rr->n }, *b;
                if (q->real->context->ops.post_recv(q->real, &w, &b)) {
                    snprintf(reply, n, "err post a receive again on queue pair %u", q->v.qp_num);
                    bad = 1;
                }
            }
            if (bad) {
                if (R.destroy_qp(q->real)) poisoned = 1, logq("undo: queue pair %u could not be destroyed", q->v.qp_num);
                q->real = NULL;
                break;
            }
        }
        if (map_put(&q->pd->c->qpn_v, q->real->qp_num, q->v.qp_num) ||
            (q->slot >= 0 && map_put(&q->pd->c->qpn_slot, q->real->qp_num, q->slot))) {
            snprintf(reply, n, "err queue pair %u: out of memory for its number", q->v.qp_num);
            bad = 1;
        }
    }
    int nq = n_qps;
    struct ibv_context pc;
    /* The keeper takes the files of the devices this attempt opened only
     * once the attempt passed (a device the undo closes was never the
     * keeper's), and only if that can be queued. */
    for (int i = 0; i < n_ctxs && !bad; i++)
        if (mine[i] && ctxs[i]->real &&
            (keep_files_later(ctxs[i]->real, 1) || (pc = pins_of(ctxs[i]), keep_files_later(&pc, 1)))) {
            snprintf(reply, n, "err %s: out of memory for the handover of its files", ctxs[i]->dev.name);
            bad = 1;
        }
    if (bad) keep_files_drop();
    if (bad) undo_attempt(mine);
    else __atomic_store_n(&released, 0, __ATOMIC_SEQ_CST);
    free(mine);
    /* Every device not on its own name; what does not fit is counted, not
     * cut. */
    for (int i = 0; i < n_ctxs && !bad; i++) {
        struct vctx *c = ctxs[i];
        if (!c->cap[0] || !strcmp(c->cur, c->cap)) continue;
        size_t o = strlen(moves);
        int w = snprintf(moves + o, sizeof(moves) - o, "%s%s on %s", moved ? ", " : "", c->cap, c->cur);
        if (omitted || w < 0 || o + (size_t)w >= sizeof(moves) - 24) moves[o] = 0, omitted++;  /* room for the count */
        else moved++;
    }
    if (omitted) {
        size_t o = strlen(moves);
        snprintf(moves + o, sizeof(moves) - o, "%s%d more", moved ? ", and " : "", omitted);
        moved++;
    }
    omu_unlock_log();
    keep_files_run();
    if (bad) return -1;
    snprintf(reply, n, "ok re-created %d queue pair(s)%s%s", nq, moved ? "; " : "", moves);
    return 0;
}

static void hex16(const union ibv_gid *g, char *o)
{
    for (int i = 0; i < 16; i++) sprintf(o + 2 * i, "%02x", g->raw[i]);
}

static int unhex16(const char *s, union ibv_gid *g)
{
    for (int i = 0; i < 16; i++) {
        unsigned x;
        if (sscanf(s + 2 * i, "%2x", &x) != 1) return -1;
        g->raw[i] = x;
    }
    return 0;
}

/* The port a queue pair uses: its GID, as NCCL saw it, and as it is now. */
static struct vgid *qp_gid(struct vqp *q)
{
    struct vctx *c = q->pd->c;
    int port = q->mask[0] & IBV_QP_PORT ? q->attr[0].port_num : 1;
    int idx = q->mask[1] & IBV_QP_AV && q->attr[1].ah_attr.is_global ? q->attr[1].ah_attr.grh.sgid_index : 0;
    for (int i = 0; i < c->n_gids; i++) if (c->gids[i].port == port && c->gids[i].index == idx) return &c->gids[i];
    return NULL;
}

static struct vport *ctx_port(struct vctx *c, int port)
{
    for (int i = 0; i < c->n_ports; i++) if (c->ports[i].port == port) return &c->ports[i];
    return NULL;
}

/* Lines for gpushare's exchange (two words each, as fabric handles):
 *   ibvp:<old GID>:<old LID> <new GID>:<new LID>   a port
 *   ibvn:<old GID>:<token> <count>                  how many ibvk lines this
 *                                                   process sends for it (token:
 *                                                   random, one per process)
 *   ibvq:<old GID>:<old qpn>:<token> <new qpn>      a queue pair on it
 *   ibvi:<old GID>:<old qpn>:<token> <new qpn>      a queue pair on its port that
 *                                                   NCCL had not connected (no
 *                                                   RTR address): for connections
 *                                                   NCCL makes after the restore
 *   ibvk:<old GID>:<old rkey> <new rkey>            a registration on its device */
/* The GID entry a queue pair's exchange rows go under: only for one NCCL
 * connected (it has an RTR address), the entries the restore picks again
 * (gid_used); NULL for others. A queue pair captured at INIT while its peer
 * was already at RTR (mid-connect) sends no row on purpose: NCCL connects
 * it itself after the restore with the peer's old numbers (ibv_modify_qp
 * does not translate them), so a row would let the peer reconnect to a
 * connection that does not work. Without it the remap refuses: a cold
 * start (test_ibv.py test_remap_refuses_a_queue_pair_captured_mid_connect).
 * Such a queue pair sends ibvi rows instead, under every GID entry of its
 * port that pending_gid takes, with that entry's port and key rows: only
 * ibv_modify_qp reads them, for the connection NCCL makes after the
 * restore (both ends at INIT at the capture). */
static struct vgid *map_gid(struct vqp *q) { return q->real && q->mask[1] & IBV_QP_AV ? qp_gid(q) : NULL; }

/* A queue pair NCCL had not connected at the capture (no RTR address):
 * its ibvi rows go under every GID entry of its port (pending_gid). */
static int pending_qp(const struct vqp *q) { return q->real && !(q->mask[1] & IBV_QP_AV); }
static int qp_portnum(const struct vqp *q) { return q->mask[0] & IBV_QP_PORT ? q->attr[0].port_num : 1; }

/* omu held. Whether GID entry e of c is one a queue pair captured at INIT
 * may connect from after the restore: on its port, read by NCCL with an
 * address (not an empty entry), and found again here (pick_gid, as
 * ibv_modify_qp would when the connection names it; an entry with none of
 * its address family and type left is not, and that connection fails
 * there). NCCL showed its peer one of these, so each gets the port and key
 * rows a peer translates that connection through, also when no connected
 * queue pair uses it. */
static int pending_gid(struct vctx *c, struct vgid *e)
{
    int on = 0;
    for (int i = 0; i < n_qps && !on; i++) on = qps[i]->pd->c == c && pending_qp(qps[i]) && qp_portnum(qps[i]) == e->port;
    if (!on || !memcmp(e->old.raw, (uint8_t[16]){ 0 }, 16)) return 0;
    return !e->stale || (c->real && !pick_gid(c, e));
}

static uint32_t map_token; static pid_t map_token_pid;  /* this process's token in ibvn lines */
EXPORT int nvsnap_ibv_map(FILE *fp)
{
    NOCANCEL;
    char a[33], b[33];
    int lines = 0;
    omu_lock();
    if (!map_token || map_token_pid != getpid()) {  /* a forked child gets its own */
        struct timespec t;
        clock_gettime(CLOCK_MONOTONIC, &t);
        map_token_pid = getpid();
        map_token = hash32((uint32_t)map_token_pid ^ hash32((uint32_t)t.tv_nsec) ^ (uint32_t)t.tv_sec) | 1;
        if (map_token == 0xffffffff) map_token = 1;  /* the tables' empty slot (row_parse refuses it) */
    }
    /* The entries the exchange carries: a connected queue pair uses it, or
     * pending_gid. The NIC may be open more than once (several contexts
     * with entries for the same GID): a peer reads one port, one key
     * count and the key rows per GID and sender, so those go once per old
     * GID, with the keys of every context that has an entry for it, and
     * the LID of whichever queried the port. Then each entry's queue pairs. */
    struct sent { struct vctx *c; struct vgid *e; int pend; } *sent = NULL;
    int n_sent = 0;
    for (int ci = 0; ci < n_ctxs; ci++) {
        struct vctx *c = ctxs[ci];
        for (int g = 0; g < c->n_gids; g++) {
            struct vgid *e = &c->gids[g];
            int pend = pending_gid(c, e), used = 0;
            for (int i = 0; i < n_qps && !used; i++) used = map_gid(qps[i]) == e;
            if (!pend && !used) continue;
            struct sent x = { c, e, pend };
            if (PUSHP(sent, n_sent, x)) {
                /* A missing row would let the peer use an untranslated
                 * GID and QPN. Nothing has been written to fp yet. */
                free(sent);
                omu_unlock_log();
                return -ENOMEM;
            }
        }
    }
    /* One port row per old GID: entries that shared it before (RoCE v1
     * and v2 can) but are found at different addresses here leave no
     * single answer for a peer. Refuse the exchange (the pod starts cold)
     * rather than send one of them; entries that agree still coalesce. */
    for (int j = 0; j < n_sent; j++)
        for (int k = j + 1; k < n_sent; k++)
            if (!memcmp(sent[k].e->old.raw, sent[j].e->old.raw, 16) &&
                memcmp(sent[k].e->cur.raw, sent[j].e->cur.raw, 16)) {
                hex16(&sent[j].e->old, a);
                logf_("exchange refused: GID %s (entries %d and %d of port %d) is at two addresses after the restore", a,
                      sent[j].e->index, sent[k].e->index, sent[j].e->port);
                free(sent);
                omu_unlock_log();
                return -1;
            }
    for (int j = 0; j < n_sent; j++) {
        struct vctx *c = sent[j].c;
        struct vgid *e = sent[j].e;
        int first = 1;
        for (int k = 0; k < j && first; k++) first = memcmp(sent[k].e->old.raw, e->old.raw, 16) != 0;
        hex16(&e->old, a);
        if (first) {
            struct vport *p = NULL;
            int nk = 0;
            for (int k = j; k < n_sent; k++) {
                if (memcmp(sent[k].e->old.raw, e->old.raw, 16)) continue;
                struct vport *pk = ctx_port(sent[k].c, sent[k].e->port);
                if (!p && pk && pk->queried) p = pk;
                int dup = 0;  /* a context counted once, however many of its entries share the GID */
                for (int m = j; m < k && !dup; m++) dup = sent[m].c == sent[k].c && !memcmp(sent[m].e->old.raw, e->old.raw, 16);
                for (int m = 0; m < n_mrs && !dup; m++) nk += mrs[m]->pd->c == sent[k].c && mrs[m]->real;
            }
            if (!p) p = ctx_port(c, e->port);
            hex16(&e->cur, b);
            fprintf(fp, "ibvp:%s:%u %s:%u\n", a, p ? p->old_lid : 0, b, p ? p->cur_lid : 0);
            fprintf(fp, "ibvn:%s:%u %d\n", a, map_token, nk);
            lines += 2;
            for (int k = j; k < n_sent; k++) {
                if (memcmp(sent[k].e->old.raw, e->old.raw, 16)) continue;
                int dup = 0;
                for (int m = j; m < k && !dup; m++) dup = sent[m].c == sent[k].c && !memcmp(sent[m].e->old.raw, e->old.raw, 16);
                for (int m = 0; m < n_mrs && !dup; m++)
                    if (mrs[m]->pd->c == sent[k].c && mrs[m]->real)
                        fprintf(fp, "ibvk:%s:%u %u\n", a, mrs[m]->v.rkey, mrs[m]->real->rkey), lines++;
            }
        }
        for (int i = 0; i < n_qps; i++) {
            struct vqp *q = qps[i];
            if (map_gid(q) == e)
                fprintf(fp, "ibvq:%s:%u:%u %u\n", a, q->v.qp_num, map_token, q->real->qp_num), lines++;
            else if (sent[j].pend && q->pd->c == c && pending_qp(q) && qp_portnum(q) == e->port)
                fprintf(fp, "ibvi:%s:%u:%u %u\n", a, q->v.qp_num, map_token, q->real->qp_num), lines++;
        }
    }
    free(sent);
    omu_unlock_log();
    return lines;
}

static void map_free(struct u32map *m)
{
    if (m->t) free(m->t->k), free(m->t->v), free(m->t);
    m->t = NULL;
}

/* A peer table no reader can reach any more (NCCL's calls are held). */
static void rports_free(struct rport *t, int nt)
{
    for (int i = 0; i < nt; i++)
        map_free(&t[i].keys), map_free(&t[i].qpns), map_free(&t[i].iqpns), map_free(&t[i].kcount),
            map_free(&t[i].qsend);
    free(t);
}

static struct rport *rport_get(const union ibv_gid *old)
{
    int i = rport_find(old, 0);
    if (i >= 0) return &rports[i];
    struct rport r = { .old = *old };
    if (PUSHP(rports, n_rports, r)) return NULL;  /* out of memory: the connect fails */
    return &rports[n_rports - 1];
}

/* A decimal number at *s, digits only, at most max: its value, and *s
 * moved past it. -1 for none, a sign, or a value above max. */
static int dec_u32(const char **s, uint32_t max, uint32_t *v)
{
    uint64_t x = 0;
    const char *p = *s;
    for (; *p >= '0' && *p <= '9'; p++)
        if ((x = x * 10 + (uint64_t)(*p - '0')) > max) return -1;
    if (p == *s) return -1;
    *v = (uint32_t)x, *s = p;
    return 0;
}

/* Exactly 32 hex digits at *s, as a GID; *s moved past them. */
static int hex_gid(const char **s, union ibv_gid *g)
{
    for (int i = 0; i < 32; i++)
        if (!isxdigit((unsigned char)(*s)[i])) return -1;
    if (unhex16(*s, g)) return -1;
    *s += 32;
    return 0;
}

/* One verbs row of the exchange, whole: its two words into w1 and w2 (for
 * replies), the old GID g, and per type
 *   ibvp:<GID>:<LID> <GID>:<LID>          x old LID, ng and y the new ones
 *   ibvq:<GID>:<qpn>:<token> <qpn>        x old qpn, tok sender, y new qpn
 *   ibvi:<GID>:<qpn>:<token> <qpn>        the same
 *   ibvk:<GID>:<rkey> <rkey>              x old rkey, y new rkey
 *   ibvn:<GID>:<token> <count>            x sender, y count
 * Numbers are decimal and in range (a qpn has 24 bits, a LID 16). A key of
 * a table (old qpn, old rkey, token) is never 0xffffffff, the tables' empty
 * slot; a token is never 0. -1 for anything else. */
static int row_parse(const char *row, char *w1, char *w2, union ibv_gid *g, uint32_t *x, uint32_t *tok,
                     union ibv_gid *ng, uint32_t *y)
{
    /* Exactly two words, split at blanks: no field width ends a word. */
    size_t l1 = strcspn(row, " \t");
    const char *r2 = row + l1 + strspn(row + l1, " \t");
    size_t l2 = strcspn(r2, " \t");
    if (!l1 || l1 > 159 || r2 == row + l1 || !l2 || l2 > 159 || r2[l2 + strspn(r2 + l2, " \t")]) return -1;
    memcpy(w1, row, l1), w1[l1] = 0;
    memcpy(w2, r2, l2), w2[l2] = 0;
    const char *p = w1 + 5, *q = w2;
    if (strlen(w1) < 5 || hex_gid(&p, g) || *p++ != ':') return -1;
    switch (w1[3]) {
    case 'p':
        if (dec_u32(&p, 0xffff, x) || *p || hex_gid(&q, ng) || *q++ != ':' || dec_u32(&q, 0xffff, y)) return -1;
        break;
    case 'q':
    case 'i':
        if (dec_u32(&p, 0xffffff, x) || *p++ != ':' || dec_u32(&p, 0xfffffffe, tok) || !*tok || *p ||
            dec_u32(&q, 0xffffff, y))
            return -1;
        break;
    case 'k':
        if (dec_u32(&p, 0xfffffffe, x) || *p || dec_u32(&q, 0xffffffff, y)) return -1;
        break;
    case 'n':
        if (dec_u32(&p, 0xfffffffe, x) || !*x || *p || dec_u32(&q, 0xffffff, y)) return -1;
        break;
    default:
        return -1;
    }
    return *q ? -1 : 0;
}

/* One row of the exchange into m: a second row for the same key must give
 * the same value (two processes on one port both send its rows), else -1
 * and reply. */
static int put_once(struct u32map *m, uint32_t k, uint32_t v, const char *row, char *reply, size_t n)
{
    uint32_t had;
    if (map_get(m, k, &had)) {
        if (!map_put_staged(m, k, v)) return 0;
        snprintf(reply, n, "err out of memory reading the verbs exchange (%s)", row);
        return -1;
    }
    if (had == v) return 0;
    snprintf(reply, n, "err the verbs exchange has two different rows for %s (%u and %u)", row, had, v);
    return -1;
}

/* A queue pair whose peer "connect" checks and maps: NCCL connected it,
 * and a restore re-created it (fresh), or a connect of this restore already
 * brought it to RTR or RTS (rtr.set). */
static int wants_peer(const struct vqp *q) { return (q->fresh || q->rtr.set) && q->mask[1] & IBV_QP_STATE; }
/* One of those still to be moved to RTR or RTS: NCCL's calls stay held. */
static int needs_connect(const struct vqp *q) { return q->fresh && q->mask[1] & IBV_QP_STATE; }

/* Whether port i of the exchange (rports) has all its key rows: a count
 * row, one from every process that sent queue pair rows, and as many key
 * rows as the counts add up to. -1 and reply (naming who) if not. Every
 * port in a published peer table passes: a connection may translate
 * through any of them. */
static int port_keys_ok(int i, const char *who, char *reply, size_t n)
{
    const struct u32tab *kt = rports[i].keys.t;
    uint32_t nk = kt ? (uint32_t)kt->used : 0;
    if (!rports[i].counted) {
        snprintf(reply, n, "err the verbs exchange has no key count row for %s", who);
        return -1;
    }
    const struct u32tab *st = rports[i].qsend.t;
    for (int k = 0; st && k < st->cap; k++) {
        uint32_t had;
        if (st->k[k] != 0xffffffff && map_get(&rports[i].kcount, st->k[k], &had)) {
            snprintf(reply, n, "err the verbs exchange has queue pair rows from a sender (%u) with no key count row, "
                     "for %s", st->k[k], who);
            return -1;
        }
    }
    if ((uint64_t)nk != rports[i].nkeys) {
        snprintf(reply, n, "err the verbs exchange has %u of the %llu key rows for %s", nk,
                 (unsigned long long)rports[i].nkeys, who);
        return -1;
    }
    return 0;
}

/* NCCL's RTR attributes for q, with its peer's new GID, LID and queue pair
 * number from the current exchange (rports). -1 and reply when the
 * exchange lacks them, or when q is already at RTR with another peer (it
 * cannot go back without a reset). */
static int peer_attr(struct vqp *q, struct ibv_qp_attr *a, int *ri, const char *path, int ferr, char *reply, size_t n)
{
    *a = q->attr[1];
    int i = rport_of(&a->ah_attr, a->dest_qp_num, 0);
    uint32_t qpn;
    if (i < 0 || !rports[i].port || map_get(&rports[i].qpns, a->dest_qp_num, &qpn)) {
        if (ferr)
            snprintf(reply, n, "err cannot read the verbs exchange %s (%s): no new number for the peer of queue pair %u",
                     path ? path : "(none)", strerror(ferr), q->v.qp_num);
        else
            snprintf(reply, n, "err the verbs exchange has no %s for the peer of queue pair %u (peer qpn %u)",
                     i < 0 || !rports[i].port ? "port row" : "queue pair row", q->v.qp_num, a->dest_qp_num);
        return -1;
    }
    char who[64];
    snprintf(who, sizeof(who), "the peer of queue pair %u", q->v.qp_num);
    if (port_keys_ok(i, who, reply, n)) return -1;
    struct vgid *g = qp_gid(q);
    a->dest_qp_num = qpn;
    if (a->ah_attr.is_global) {
        a->ah_attr.grh.dgid = rports[i].cur;
        if (g) a->ah_attr.grh.sgid_index = g->cur_index;
    }
    a->ah_attr.dlid = rports[i].cur_lid;
    if (q->rtr.set) {  /* connected in this restore: the same peer, field by field */
        char was[33], now[33];
        const char *f = NULL;
        if (q->rtr.qpn != a->dest_qp_num)
            f = "qpn", snprintf(was, sizeof(was), "%u", q->rtr.qpn), snprintf(now, sizeof(now), "%u", a->dest_qp_num);
        else if (q->rtr.lid != a->ah_attr.dlid)
            f = "LID", snprintf(was, sizeof(was), "%u", q->rtr.lid), snprintf(now, sizeof(now), "%u", a->ah_attr.dlid);
        else if (a->ah_attr.is_global && memcmp(q->rtr.gid.raw, a->ah_attr.grh.dgid.raw, 16))
            f = "GID", hex16(&q->rtr.gid, was), hex16(&a->ah_attr.grh.dgid, now);
        if (f) {
            snprintf(reply, n, "err queue pair %u was connected to peer %s %s in this restore, and this exchange gives %s",
                     q->v.qp_num, f, was, now);
            return -1;
        }
    }
    *ri = i;
    return 0;
}

/* omu held. The set for old GID g in t (made if missing). */
static struct avoid_set *avoid_get(struct avoid_set **t, int *nt, const union ibv_gid *g)
{
    for (int i = 0; i < *nt; i++) if (!memcmp((*t)[i].old.raw, g->raw, 16)) return &(*t)[i];
    struct avoid_set x = { .old = *g };
    if (PUSHP(*t, *nt, x)) return NULL;
    return &(*t)[*nt - 1];
}

/* omu held. g, a new GID of a's old one, kept beside those it had. */
static int avoid_alias(struct avoid_set *a, const union ibv_gid *g)
{
    if (!memcmp(a->old.raw, g->raw, 16)) return 0;
    for (int i = 0; i < a->n_cur; i++) if (!memcmp(a->cur[i].raw, g->raw, 16)) return 0;
    return PUSHP(a->cur, a->n_cur, *g);
}

static void avoid_free(struct avoid_set *t, int nt)
{
    for (int i = 0; i < nt; i++) map_free(&t[i].q), map_free(&t[i].k), free(t[i].cur);
    free(t);
}

/* omu held. Into *t, from the exchange at path: the old numbers of the
 * queue pair and key rows, per GID, with the port row's new GID. Every
 * connect reads them, also one with nothing to reconnect (another process
 * on the same port may have had numbers the provider now hands this one).
 * -1 (*t freed) when the exchange cannot be read whole, or a verbs row
 * does not parse. -ENOMEM when a reservation could not be recorded. */
static int avoid_read(const char *path, struct avoid_set **t, int *nt)
{
    FILE *fp = path ? fopen(path, "re") : NULL;
    char line[400], w1[160], w2[160];
    int bad = !fp, cont = 0;
    *t = NULL, *nt = 0;
    while (fp && !bad && fgets(line, sizeof(line), fp)) {
        int whole = strchr(line, '\n') || feof(fp), skip = cont;
        cont = !whole;
        char *row = line + strspn(line, " \t");
        if (skip || (strncmp(row, "ibvq:", 5) && strncmp(row, "ibvi:", 5) && strncmp(row, "ibvk:", 5) &&
                     strncmp(row, "ibvp:", 5)))
            continue;
        row[strcspn(row, "\n")] = 0;
        union ibv_gid g, ng;
        uint32_t x = 0, y = 0, tok = 0;
        if (!whole || row_parse(row, w1, w2, &g, &x, &tok, &ng, &y)) bad = 1;
        else {
            struct avoid_set *a = avoid_get(t, nt, &g);
            if (!a || (row[3] == 'p' ? avoid_alias(a, &ng) :
                       map_put_staged(row[3] == 'k' ? &a->k : &a->q, x, 1)))
                bad = ENOMEM;
        }
    }
    if (fp && !bad && ferror(fp)) bad = 1;
    if (fp) fclose(fp);
    if (bad) avoid_free(*t, *nt), *t = NULL, *nt = 0;
    return -bad;
}

/* omu held. When publishing a new table the new reservations replace
 * the old ones. Otherwise peers may still translate through either set.
 * Merge the old into the private copy so an allocation failure leaves
 * the last complete set and every device's cached GID scan intact. */
static int avoid_take(int published, struct avoid_set *t, int nt)
{
    for (int i = 0; !published && i < n_avoid; i++) {
        struct avoid_set *a = avoid_get(&t, &nt, &avoid[i].old);
        if (!a) goto fail;
        for (int j = 0; j < avoid[i].n_cur; j++)
            if (avoid_alias(a, &avoid[i].cur[j])) goto fail;
        struct u32map *from[2] = { &avoid[i].q, &avoid[i].k }, *to[2] = { &a->q, &a->k };
        for (int m = 0; m < 2; m++)
            for (int j = 0; from[m]->t && j < from[m]->t->cap; j++)
                if (from[m]->t->k[j] != 0xffffffff && map_put_staged(to[m], from[m]->t->k[j], 1)) goto fail;
    }
    avoid_free(avoid, n_avoid);
    avoid = t, n_avoid = nt;
    avoid_epoch++;
    return 0;
fail:
    avoid_free(t, nt);
    return -1;
}

/* Read every process's lines, then bring each queue pair to RTR and RTS
 * as NCCL did, with the peer's new GID, LID and queue pair number. Only
 * this exchange counts: what an earlier restore's said is forgotten, and
 * every queue pair is checked against it before any is changed. */
EXPORT int nvsnap_ibv_connect(const char *path, char *reply, size_t n)
{
    NOCANCEL;
    char w1[160], w2[160];
    /* A call that reaches the gate while NCCL's calls are held counts in
     * inflight for a moment before it waits: let it pass (as stop_calls). */
    for (double t0 = now_s(); __atomic_load_n(&suspended, __ATOMIC_SEQ_CST) &&
                              __atomic_load_n(&inflight, __ATOMIC_SEQ_CST) && now_s() - t0 < 2;)
        usleep(1000);
    omu_lock();
    struct avoid_set *n_av = NULL;
    int nn_av = 0;
    int av = avoid_read(path, &n_av, &nn_av);
    int want = 0;
    int held = __atomic_load_n(&suspended, __ATOMIC_SEQ_CST) && !__atomic_load_n(&inflight, __ATOMIC_SEQ_CST);
    int reading = 0;  /* live queue pairs that translate through the current peer table */
    for (int i = 0; i < n_qps; i++) want += wants_peer(qps[i]), reading += qps[i]->remote >= 0;
    /* Nothing re-created: with NCCL's calls held and no queue pair reading
     * the peer table, it is still taken from this exchange (connections
     * NCCL makes after the restore translate through it); otherwise the
     * mapping is left alone. */
    if (av == -ENOMEM || !held || (!want && reading)) {
        int failed = av == -ENOMEM || (!av && avoid_take(0, n_av, nn_av));
        omu_unlock_log();
        if (failed) snprintf(reply, n, "err out of memory reserving verbs numbers");
        else if (want) snprintf(reply, n, "err NCCL's verbs calls are not held (or one is in progress): "
                                "cannot reconnect %d queue pair(s)", want);
        else snprintf(reply, n, "ok reconnected 0 queue pair(s)");
        return failed || want ? -1 : 0;
    }
    /* This exchange goes into a table of its own, which replaces the last
     * validated one only once every queue pair checks out: a refused remap
     * leaves the last one in place (the data path reads rports[q->remote]
     * without a lock, and NCCL's calls are held). rport_get and peer_attr
     * work on rports, so the new table stands in while it is built. */
    struct rport *keep = rports;
    int n_keep = n_rports;
    rports = NULL, n_rports = 0;
    FILE *fp = path ? fopen(path, "re") : NULL;
    int ferr = fp ? 0 : path ? errno : ENOENT, bad = 0, nq = 0, ri;
    /* With nothing to reconnect, this connect only publishes the table: an
     * exchange it cannot open would publish an empty one, and connections
     * NCCL makes after the restore would go out untranslated. It fails and
     * keeps the last one. (A queue pair that wants a peer fails in
     * peer_attr, which names it.) */
    if (!fp && !want) {
        snprintf(reply, n, "err cannot read the verbs exchange %s (%s): the peer table is kept", path ? path : "(none)",
                 strerror(ferr));
        bad = 1;
    }
    /* One row a line. Other record types (fabric handles) share the file:
     * only the verbs rows are read (classified after leading blanks), and
     * one that does not parse exactly (row_parse) fails it. */
    char line[400];
    int cont = 0;
    while (fp && !bad && fgets(line, sizeof(line), fp)) {
        int whole = strchr(line, '\n') || feof(fp), skip = cont;
        cont = !whole;
        char *row = line + strspn(line, " \t");
        if (skip || (strncmp(row, "ibvp:", 5) && strncmp(row, "ibvq:", 5) && strncmp(row, "ibvi:", 5) &&
                     strncmp(row, "ibvk:", 5) && strncmp(row, "ibvn:", 5)))
            continue;
        union ibv_gid g, ng;
        uint32_t x = 0, y = 0, tok = 0;
        row[strcspn(row, "\n")] = 0;
        if (!whole || row_parse(row, w1, w2, &g, &x, &tok, &ng, &y)) {
            snprintf(reply, n, "err the verbs exchange has a malformed row: %.100s", row);
            bad = 1;
        } else if (!rport_get(&g)) {
            snprintf(reply, n, "err out of memory reading the verbs exchange (%s)", w1);
            bad = 1;
        } else if (row[3] == 'p') {
            struct rport *r = rport_get(&g);
            if (r->port && (memcmp(r->cur.raw, ng.raw, 16) || r->old_lid != x || r->cur_lid != y)) {
                snprintf(reply, n, "err the verbs exchange has two different rows for %s", w1);
                bad = 1;
            }
            r->cur = ng, r->old_lid = x, r->cur_lid = y, r->port = 1;
        } else if (row[3] == 'q' || row[3] == 'i') {
            struct rport *r = rport_get(&g);
            bad = put_once(row[3] == 'q' ? &r->qpns : &r->iqpns, x, y, w1, reply, n) < 0;
            if (!bad && map_put_staged(&r->qsend, tok, 1)) {
                snprintf(reply, n, "err out of memory reading the verbs exchange (%s)", w1);
                bad = 1;
            }
        } else if (row[3] == 'k') {
            bad = put_once(&rport_get(&g)->keys, x, y, w1, reply, n) < 0;
        } else {
            struct rport *r = rport_get(&g);
            uint32_t had;
            int fresh = map_get(&r->kcount, x, &had) != 0;
            bad = put_once(&r->kcount, x, y, w1, reply, n) < 0;
            if (!bad && fresh) r->nkeys += y, r->counted = 1;
        }
    }
    if (fp && !bad && ferror(fp)) {  /* not the end of the file: a read error */
        snprintf(reply, n, "err cannot read the verbs exchange %s: %s", path, strerror(errno));
        bad = 1;
    }
    if (fp) fclose(fp);
    struct ibv_qp_attr a;
    for (int i = 0; i < n_qps && !bad; i++)
        if (wants_peer(qps[i]) && peer_attr(qps[i], &a, &ri, path, ferr, reply, n)) bad = 1;
    /* Every other port too: connections NCCL makes after the restore
     * translate through any of them (ibv_modify_qp, w_post_send). */
    for (int i = 0; i < n_rports && !bad; i++) {
        char who[48];
        snprintf(who, sizeof(who), "port ");
        hex16(&rports[i].old, who + 5);
        if (!rports[i].port) {  /* rows of a GID with no new GID and LID to translate to: unusable */
            snprintf(reply, n, "err the verbs exchange has no port row for %s", who);
            bad = 1;
        } else if (port_keys_ok(i, who, reply, n)) {
            bad = 1;
        }
    }
    /* A transient read failure on the first pass must not publish a
     * peer table without reservations, even if the second pass succeeded. */
    if (av && !bad) {
        snprintf(reply, n, "err could not read the verbs reservations");
        bad = 1;
    } else if (!av && avoid_take(!bad, n_av, nn_av)) {
        snprintf(reply, n, "err out of memory reserving verbs numbers");
        bad = 1;
    }
    struct rport *gone = bad ? rports : keep;  /* the table that loses: this one if refused */
    int n_gone = bad ? n_rports : n_keep;
    if (bad) rports = keep, n_rports = n_keep;
    for (int i = 0; i < n_qps && !bad; i++)  /* every index into the new table, before any can fail */
        qps[i]->remote = wants_peer(qps[i]) && !peer_attr(qps[i], &a, &ri, path, ferr, reply, n) ? ri : -1;
    rports_free(gone, n_gone);
    for (int i = 0; i < n_qps && !bad; i++) {
        struct vqp *q = qps[i];
        if (!wants_peer(q)) continue;  /* not re-created, or never connected */
        (void)peer_attr(q, &a, &ri, path, ferr, reply, n);  /* checked above */
        /* A retry after a failure past RTR goes on from RTR (same peer); one
         * already at RTS only maps its peer again. */
        int e = 0;
        if (q->fresh == 1) {
            if (q->has_ece && R.set_ece) R.set_ece(q->real, &q->ece);
            if (!(e = R.modify_qp(q->real, &a, q->mask[1]))) {
                q->fresh = 2;
                q->rtr.set = 1, q->rtr.qpn = a.dest_qp_num, q->rtr.lid = a.ah_attr.dlid, q->rtr.gid = a.ah_attr.grh.dgid;
            }
        }
        if (!e && q->fresh == 2 && q->mask[2]) e = R.modify_qp(q->real, &q->attr[2], q->mask[2]);
        if (e) {
            snprintf(reply, n, "err reconnect queue pair %u to %s: %s", q->v.qp_num, q->fresh == 1 ? "RTR" : "RTS",
                     strerror(e > 0 ? e : errno));
            bad = 1;
            break;
        }
        q->remote = ri;
        q->fresh = 0;
        nq++;
    }
    omu_unlock_log();
    if (bad) return -1;
    if (nq) __atomic_store_n(&translated, 1, __ATOMIC_SEQ_CST);
    snprintf(reply, n, "ok reconnected %d queue pair(s)", nq);
    return 0;
}

/* Let NCCL's verbs calls run again (gpushare "resume", or anything that
 * lets the process run again after a fence without a release). Not while
 * the real objects are gone: a call would use a destroyed one. */
EXPORT void nvsnap_ibv_open(void)
{
    NOCANCEL;
    if (doomed()) {
        static int said;
        if (!__atomic_exchange_n(&said, 1, __ATOMIC_SEQ_CST))
            logf_("open: a release refused after the fence: NCCL's verbs calls stay held");
        return;
    }
    NVSNAP_IBV_OPEN_HOOK();
    omu_lock();
    int gone = __atomic_load_n(&released, __ATOMIC_SEQ_CST), pending = 0;
    for (int i = 0; i < n_qps; i++) pending += needs_connect(qps[i]);  /* re-created, not reconnected yet */
    if (!gone && !pending) {
        __atomic_store_n(&fenced, 0, __ATOMIC_SEQ_CST);
        for (int i = 0; i < n_qps; i++) qps[i]->rtr.set = 0;  /* NCCL runs on them: this restore's connect is done */
    }
    omu_unlock_log();
    if (gone) { logf_("open: NCCL's verbs objects are not re-created: its calls stay held"); return; }
    if (pending) { logf_("open: %d queue pair(s) not reconnected yet: NCCL's calls stay held", pending); return; }
    reopen();  /* not if a doom came after the check above */
}

/* 1 once a release refused after a fence (see doomed): the process must
 * not run again. */
EXPORT int nvsnap_ibv_doomed(void) { return !!doomed(); }

/* gpushare's "release" could not run at all (its state lock was busy)
 * after a fence: as a refused release, keep NCCL's calls held for good.
 * 1 when fenced (now doomed), else 0 and nothing changes. Takes no lock. */
EXPORT int nvsnap_ibv_doom_if_fenced(void)
{
    if (!__atomic_load_n(&fenced, __ATOMIC_SEQ_CST)) return 0;
    if (doom())
        logf_("release did not run after the fence: NCCL's verbs calls stay held for good; the process cannot run again");
    return 1;
}

/* The files NCCL's open devices hold (each real context's command and
 * event file, and this library's copy of each), at most max of them in
 * fds; returns how many there are. gpushare's "mx" and "nixl" pauses and
 * its quiesce leave these to nvsnap_ibv_suspend, which closes them,
 * instead of failing on them. A number is listed only while it is still
 * the file the context opened there, and its copy is still the one this
 * library made (pin_ours): one closed behind this library and reused by
 * another file (another verbs device, say), or a copy whose number the app
 * got back for its own file, is left out, so the checks count it and
 * refuse. With kcmp denied from the start (by_number) no copy exists, and
 * a context's numbers are listed as they are, unproven, as main did. fds
 * may be NULL with max 0, to ask how many. -1 once tainted:
 * no list may be taken for NCCL's. */
EXPORT int nvsnap_ibv_fds(int *fds, int max)
{
    NOCANCEL;
    int k = 0;
    if (__atomic_load_n(&tainted, __ATOMIC_SEQ_CST)) return -1;
    omu_lock();
    for (int i = 0; i < n_ctxs; i++) {
        struct vctx *c = ctxs[i];
        if (!c->real) continue;
        int fd[2] = { c->real->cmd_fd, c->real->async_fd };
        for (int j = 0; j < 2; j++) {
            if (by_number(c, j)) {  /* kcmp denied from the start: as main */
                if (k < max) fds[k] = fd[j];
                k++;
                continue;
            }
            if (!pin_ours(c, j)) continue;
            if (k < max) fds[k] = fd[j];
            k++;
            if (k < max) fds[k] = c->pin[j];
            k++;
        }
    }
    omu_unlock_log();
    return k;
}

/* How many RDMA devices NCCL has open (it opens them even when it
 * connects no queue pair: one node, NVLink only). */
EXPORT int nvsnap_ibv_count(void)
{
    NOCANCEL;
    omu_lock();
    int r = n_ctxs;
    omu_unlock_log();
    /* A context it could not record (out of memory) is open too: gpushare
     * then fences, and the fence refuses (shim_oom). */
    if (!r && __atomic_load_n(&oom, __ATOMIC_SEQ_CST)) r = 1;
    return r;
}
