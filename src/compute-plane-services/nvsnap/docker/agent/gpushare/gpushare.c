/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * nvsnap gpushare — release/remap cross-process cuMem mappings around a CUDA
 * checkpoint. See gpushare.h.
 *
 * Built as libnvsnap_gpushare.so and loaded with LD_PRELOAD. CUDA libraries
 * (cudart, NCCL, PyTorch) fetch driver entry points with dlsym() on a
 * libcuda handle and with cuGetProcAddress(), which LD_PRELOAD alone does
 * not intercept, so both are hooked here.
 *
 * "release" must not race with the app: while it is pending, kernel and
 * graph launches wait in a gate (in our wrapper, outside the driver, so
 * cuCheckpointProcessLock still succeeds), in-flight GPU work is drained,
 * then the imported mappings are dropped. "remap" opens the gate again.
 *
 * Locking. One mutex, mu (the "state lock"), guards the tables below. The
 * rule: an app thread holding mu makes no call into the real driver that
 * may wait for another thread, another process or another device. Other
 * threads need mu to make progress: the app's other threads (NCCL's proxy
 * thread exports a multicast object to the late ranks through w_export)
 * and the control thread (peers' "whose" lookups from their w_import). A
 * driver call that waits for them under mu is a deadlock: cuMemMap of a
 * multicast object waits until every device has joined it, and a device
 * whose rank still waits for that export never joins. Such a wrapper looks
 * its handle up under mu, drops mu for the driver call, then takes mu
 * again and finds its entries again by handle value (indices can move); a
 * failed call changes no table. The memory gate (mgate), entered before mu
 * and left after it, keeps "quiesce" and "release" out while the call runs
 * without mu, and what other threads do to the handle meanwhile is
 * recorded where the wrapper finds it (struct pend). See "Driver calls
 * under mu" for the calls that stay under mu, and why each may. Binds and
 * unbinds of one multicast object run one at a time (mcobj.bindop), so
 * that its mcbinds entries are in the driver's order; they wait for each
 * other with mu released (bind_cv).
 */
#define _GNU_SOURCE
#include <cuda.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <execinfo.h>
#include <fcntl.h>
#include <limits.h>
#include <link.h>
#include <linux/kcmp.h>
#include <linux/netlink.h>
#include <linux/rtnetlink.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/time.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "gpushare.h"
#include "nvsnap_ucx.h"
#include "nocancel.h"

#define MAX_ACC 8

/* Write a log line to stderr. A dead stderr (a pipe whose reader has gone)
 * must never end the process: the write raises SIGPIPE on this thread, and
 * its default action kills. SIGPIPE is blocked on this thread only, around
 * the write; the one the write raised is taken back with a zero-timeout
 * sigtimedwait, unless one was pending before (the application's, which
 * stays). The application's disposition, every other thread's mask, and
 * errno are left as they were. */
static __thread int log_quiet;  /* this thread writes no log: see kwhose_main */
static void log_write(const char *b, size_t n)
{
    if (log_quiet) return;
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

static void logf_(const char *fmt, ...)
{
    char buf[512];
    int off = snprintf(buf, sizeof(buf), "[nvsnap-gpushare %d] ", getpid());
    va_list ap;
    va_start(ap, fmt);
    off += vsnprintf(buf + off, sizeof(buf) - off - 1, fmt, ap);
    va_end(ap);
    if (off > (int)sizeof(buf) - 2) off = sizeof(buf) - 2;
    buf[off++] = '\n';
    log_write(buf, off);
}

/* ── Real symbols ─────────────────────────────────────────────────────── */

typedef void *(*dlsym_fn)(void *, const char *);
static dlsym_fn real_dlsym_fn;
/* Device memory lists live, plus creates under way: one count, so one load
 * sees a create and the list it makes. See ucp_device_local_mem_list_create. */
static int ucx_dev_live;
/* A child cannot pass a parent's stand-in or request through to UCX.
 * Sticky across further forks, even after the tables have been detached. */
static int ux_inherited;
/* Lists this process has made, ever (released ones included): after a
 * rebuild every create fails before it reaches UCX, so none is made then. */
static int ucx_dev_made;

/* UCX's GPU-device API (see ucp_device_local_mem_list_create): GPU kernels
 * hold NIC handles that no release can take back. 1 (reply set) while a
 * device memory list is live, or once the process has made one, for
 * good (a capture needs a quiesce that passes, so no rebuild follows):
 * after a rebuild every create fails (its parameters hold handles this library
 * does not map), so a process that makes its lists again after a restore
 * (as it made them before) would be restored "ok" and then break. It is
 * not captured. */
static int ucx_dev_refused(char *reply, size_t n)
{
    int dl = __atomic_load_n(&ucx_dev_live, __ATOMIC_SEQ_CST);
    int made = __atomic_load_n(&ucx_dev_made, __ATOMIC_SEQ_CST);
    if (dl <= 0 && !made) return 0;
    if (dl > 0)
        snprintf(reply, n, "err UCX's GPU-device API is in use (%d device memory list(s)): GPU kernels hold NIC "
                 "handles that no release can take back", dl);
    else
        snprintf(reply, n, "err UCX's GPU-device API was used (%d device memory list(s) made, none live): a list "
                 "made again after a restore could not be (its parameters hold UCX handles this library does not "
                 "map)", made);
    return 1;
}

/* glibc's dlsym (ours is exported over it), read atomically by every
 * caller. No lock and no pthread_once: a caller that waited on another
 * thread's lookup could deadlock, since dlvsym takes the loader lock, which
 * a constructor calling our dlsym already holds. Racing first callers each
 * look it up and store the same address. Each attempt goes to a local and
 * only the one found is stored, so no caller ever gets a NULL that a later
 * attempt replaces (glibc before 2.34 has no GLIBC_2.34 dlsym). */
static dlsym_fn real_dlsym(void)
{
    dlsym_fn f = __atomic_load_n(&real_dlsym_fn, __ATOMIC_ACQUIRE);
    if (f) return f;
    f = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.34");
    if (!f) f = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.2.5");  /* x86_64 */
    if (!f) f = (dlsym_fn)dlvsym(RTLD_NEXT, "dlsym", "GLIBC_2.17");   /* aarch64 */
    if (f) __atomic_store_n(&real_dlsym_fn, f, __ATOMIC_RELEASE);
    return f;
}

static void *cuda_sym(const char *name)
{
    static void *lib;
    if (!lib) lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_NOLOAD);
    if (!lib) lib = dlopen("libcuda.so.1", RTLD_LAZY);
    return lib ? real_dlsym()(lib, name) : NULL;
}

#define STR_(x) #x
#define STR(x) STR_(x)
/* Call a driver function we do not wrap (macro-expanded name, e.g. _v2). */
#define CU(fn, ...) ({ static __typeof__(&fn) p_; \
    if (!p_) p_ = (__typeof__(&fn))cuda_sym(STR(fn)); \
    p_ ? p_(__VA_ARGS__) : CUDA_ERROR_NOT_FOUND; })

/* ── IMEX channel ─────────────────────────────────────────────────────── */

/* Fabric handles need the driver client to be subscribed to an IMEX
 * channel. libcuda subscribes once, with the RM control
 * NV0000_CTRL_CMD_CLIENT_SUBSCRIBE_TO_IMEX_CHANNEL on its root client,
 * passing the fd of /dev/nvidia-caps-imex-channels/channelN. A driver
 * restore (610) closes that fd and re-creates the root client without the
 * subscription, and libcuda never subscribes again: fabric create, import
 * and multicast fail with NOT_PERMITTED. So the shim watches libcuda's
 * ioctls for root clients and the subscription, and after a restore
 * subscribes the new root client again: at once in the ioctl that creates
 * it, and after "load" (imex_resubscribe) in the next ioctl libcuda makes
 * on each root client it knows. Always on the fd of that call, libcuda's
 * own number while its call runs: the shim keeps no copy of it. The RM ABI is
 * from open-gpu-kernel-modules (nvos.h, nv_escape.h, ctrl0000client.h). */
struct rm_control { uint32_t hClient, hObject, cmd, flags; uint64_t params; uint32_t paramsSize, status; };
struct rm_alloc { uint32_t hRoot, hObjectParent, hObjectNew, hClass; uint64_t pAllocParms, pRights;
                  uint32_t paramsSize, flags, status; };
struct rm_subscribe { uint64_t devDescriptor; uint32_t channel, pad; };
struct rm_os_event { uint32_t hClient, hDevice, fd, status; };
/* NV00F9_ALLOCATION_PARAMETERS (cl00f9.h): import of a fabric handle */
struct rm_fabric_import { uint32_t imexChannel; uint8_t packet[32]; uint16_t index; uint32_t flags;
                          uint64_t pOsEvent, id; };
#define NV_ESC_ALLOC_OS_EVENT 206
#define NV00F9_MEMORY_FABRIC_IMPORT_V2 0xf9
#define NV_ERR_OBJECT_NOT_FOUND 0x57
#define NV_ESC_RM_CONTROL 0x2A
#define NV_ESC_RM_ALLOC 0x2B
#define NV01_ROOT_CLIENT 0x41
#define CMD_SUBSCRIBE_IMEX 0xd08
#define NV_IOC(nr, T) ((3UL << 30) | ((unsigned long)sizeof(T) << 16) | ('F' << 8) | (nr))

#define N_ROOTS 64
/* Newest root clients, a ring: handles only, never their fds (each is
 * subscribed on the fd of a call of libcuda's that names it). due: to be
 * subscribed again at that call (imex_resubscribe; imex_due counts them). */
static struct { uint32_t h; int due; } roots[N_ROOTS];
static int imex_due;
static unsigned n_roots;
static char imex_path[64];                      /* channel libcuda subscribed to */
static pthread_mutex_t imex_mu = PTHREAD_MUTEX_INITIALIZER;
static int (*real_ioctl)(int, unsigned long, ...);
/* A shim-owned fd kept in a global or static variable (lease_fd,
 * listen_fd, evs[].fd) is released only here: the variable is swapped to
 * -1 before the number is closed. A concurrent release cannot close
 * the number again after the application reuses it. Such a variable
 * is set only with the fd already open. tests/gpushare/host/test_import_keeper.py
 * checks that no other close() of one is in the source. */
static void shim_fd_close(int *v)
{
    int f = __atomic_exchange_n(v, -1, __ATOMIC_SEQ_CST);
    if (f >= 0) close(f);
}

/* Kernel ID of an eventfd in the named thread's table, or -1. */
static long long task_eventfd_id(pid_t tid, int fd)
{
    char p[80], b[1024];
    snprintf(p, sizeof(p), "/proc/self/task/%d/fdinfo/%d", tid, fd);
    int d = open(p, O_RDONLY | O_CLOEXEC);
    if (d < 0) return -1;
    ssize_t n = read(d, b, sizeof(b) - 1);
    close(d);
    if (n <= 0) return -1;
    b[n] = 0;
    static const char key[] = "eventfd-id:";
    for (char *l = b; l && *l; l = strchr(l, '\n') ? strchr(l, '\n') + 1 : NULL)
        if (!strncmp(l, key, sizeof(key) - 1)) return strtoll(l + sizeof(key) - 1, NULL, 10);
    return -1;
}

/* Fork contract (docs/design/GPUSHARE.md): the shim's state is for one
 * process image. img points at a page mapped MADV_WIPEONFORK, which the
 * kernel zeroes in every child of a fork or a clone without CLONE_VM:
 * img[0] set means this image's state is valid, img[1] is the claim of
 * the thread that resets it in a child made without the atfork handlers
 * (_Fork, a raw clone). Every lock of the shim's is taken through slock
 * (or lock_ctl, lock_within), and every gate entry and every use of an import event starts
 * here, so no thread of such a child takes a lock before the reset. Where
 * MADV_WIPEONFORK is missing (Linux before 4.14), the pid is compared. */
static int *img;
static int img_pidmode;
static pid_t img_pid, img_claim;
static void shim_reset(void);
static void img_init(void)
{
    if (__atomic_load_n(&img, __ATOMIC_SEQ_CST)) return;
    static int fallback[2];
    long ps = sysconf(_SC_PAGESIZE);
    int *p = mmap(NULL, ps > 0 ? (size_t)ps : 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
#ifndef MADV_WIPEONFORK
#define MADV_WIPEONFORK 18
#endif
    if (p != MAP_FAILED && madvise(p, ps > 0 ? (size_t)ps : 4096, MADV_WIPEONFORK) != 0) {
        munmap(p, ps > 0 ? (size_t)ps : 4096);
        p = MAP_FAILED;
    }
    if (p == MAP_FAILED) {
        p = fallback;
        __atomic_store_n(&img_pid, getpid(), __ATOMIC_SEQ_CST);
        __atomic_store_n(&img_claim, getpid(), __ATOMIC_SEQ_CST);
        __atomic_store_n(&img_pidmode, 1, __ATOMIC_SEQ_CST);
    }
    p[0] = p[1] = 1;
    int *none = NULL;
    if (!__atomic_compare_exchange_n(&img, &none, p, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST) && p != fallback)
        munmap(p, ps > 0 ? (size_t)ps : 4096);
}
static void shim_image_slow(void)
{
    int *p = __atomic_load_n(&img, __ATOMIC_SEQ_CST);
    if (!p) {  /* before the constructor (another library's calls the shim): this image's */
        img_init();
        return;
    }
    if (__atomic_load_n(&img_pidmode, __ATOMIC_SEQ_CST)) {
        pid_t me = getpid();
        if (__atomic_load_n(&img_pid, __ATOMIC_SEQ_CST) == me) return;
        if (__atomic_exchange_n(&img_claim, me, __ATOMIC_SEQ_CST) != me) {
            shim_reset();
            __atomic_store_n(&img_pid, me, __ATOMIC_SEQ_CST);
        } else
            while (__atomic_load_n(&img_pid, __ATOMIC_SEQ_CST) != me) sched_yield();
        return;
    }
    if (__atomic_load_n(&p[0], __ATOMIC_SEQ_CST)) return;
    if (!__atomic_exchange_n(&p[1], 1, __ATOMIC_SEQ_CST)) {
        shim_reset();
        __atomic_store_n(&p[0], 1, __ATOMIC_SEQ_CST);
    } else
        while (!__atomic_load_n(&p[0], __ATOMIC_SEQ_CST)) sched_yield();
}
static inline void shim_image(void)
{
    int *p = __atomic_load_n(&img, __ATOMIC_ACQUIRE);
    if (__builtin_expect(p && !img_pidmode && __atomic_load_n(&p[0], __ATOMIC_ACQUIRE), 1)) return;
    shim_image_slow();
}
/* Every lock of the shim's (global mutexes) is taken here. */
static inline int slock(pthread_mutex_t *m)
{
    shim_image();
    return pthread_mutex_lock(m);
}

/* OS events the shim registered for imports after a restore, by client
 * (see ioctl). libcuda waits on, and reads, the event fd it holds, which
 * is -1: this thread's last import event stands in for it (ioctl, poll,
 * ppoll). The thread holds no fd number, only a reference: the slot and
 * the generation of the event it was made in (gen, never reused). A use
 * resolves it to the fd with a use counted in st (ev_use, ev_done); every
 * exit from the call ends it, cancellation included (stand_in_cancel; the
 * ioctl is not cancellable).
 *
 * "release" never waits for a use and never refuses for one, and it needs
 * no new fd: the wake eventfd (ev_wake_fd, signalled, made with the first
 * event) exists already. It retires each event (ev_retire): while holding
 * a use, it marks the event retired, then, if another use holds it, puts
 * the wake eventfd at the event's number (dup3 over a number the shim
 * owns), then ends its use; the last use closes the number (ev_drop). So
 * no number is closed while a use holds it, none is reused under one, and
 * any call that can see the eventfd sees the event as stale already
 * (ev_stale): it answers as libcuda's own call on fd -1 would. A poll or
 * ppoll on only a negative fd waits out the rest of its timeout and
 * returns 0 (forever with none; -1 EINTR on a signal); an ioctl returns
 * -1 EBADF. A failed dup3 (e.g. the fd limit was lowered below the
 * event's number) fails release. Until the last use closes the device,
 * each subsequent release must try the replacement again.
 *
 * The tool sends "release" before it freezes the app's threads
 * (nvsnap-gpu-suspend: release, lock, the memory guard, then the freeze).
 * A libcuda thread may therefore be inside the kernel's poll on the
 * device file at release. dup3 replaces the number, not the file that
 * poll waits on, so the thread keeps waiting on the device file until:
 * its timeout (0, answered as on fd -1: 0); a real event on that file (1:
 * stale, so revents are cleared and the rest of the timeout is waited on
 * fd -1; follow-up G6); a signal (-1 EINTR); or the tool's freeze, whose
 * PTRACE_INTERRUPT ends the kernel's wait and its reference to the device
 * file before the dump. At the thaw the call restarts, reads the number
 * again, finds the wake eventfd readable, and answers as on fd -1 (0 after
 * the rest of its timeout). A poll that took its use before the retire
 * and enters the kernel after it finds the eventfd readable: the same
 * answer. st: the uses, and EV_RETIRED; once retired, no use is counted
 * again until import_event makes a new event in that slot (fd and gen
 * first, then st 0). */
#define EV_RETIRED 0x40000000
#define EV_RETRY   0x20000000  /* retired but the device still needs replacing */
static struct { uint32_t h; int fd; unsigned gen; int st; } evs[16];
static unsigned evs_gen;  /* imex_mu: the last event's generation (0: none yet) */
/* The wake eventfd (see evs): made by the first import_event (imex_mu),
 * initially readable and kept for the process image. */
static int ev_wake_fd = -1;
static __thread struct { int slot; unsigned gen; } import_ref = { -1, 0 };

/* Test hook (the host tests define it before including this file):
 * nothing in a build of the library. In ev_use, after the reference is
 * resolved to fd, before the use. */
#ifndef GPUSHARE_EV_USE_HOOK
#define GPUSHARE_EV_USE_HOOK(fd) do {} while (0)
#endif

/* A use of slot i ends; the last one of a retired event closes it. */
static void ev_drop(int i)
{
    int st = __atomic_sub_fetch(&evs[i].st, 1, __ATOMIC_SEQ_CST);
    if (st == EV_RETIRED || st == (EV_RETIRED | EV_RETRY)) {
        shim_fd_close(&evs[i].fd);
        /* With a failed wake, keep the slot unavailable to both retry
         * and reuse until the last user's close has finished. */
        if (st & EV_RETRY) __atomic_store_n(&evs[i].st, EV_RETIRED, __ATOMIC_SEQ_CST);
    }
}

/* Only the control thread's table can own an event. The thread group
 * leader can unshare its table just like a worker. The control thread
 * publishes its tid first, before taking any lock. */
static pid_t ev_ctl_tid;
static int ev_control_table(void)
{
    /* poll can be cancelled before it counts a use. Close all temporary
     * descriptors before restoring cancellation for the actual wait. */
    NOCANCEL;
    pid_t tid = __atomic_load_n(&ev_ctl_tid, __ATOMIC_SEQ_CST);
    for (int i = 0; tid < 0 && i < 100; i++) {
        usleep(1000);
        tid = __atomic_load_n(&ev_ctl_tid, __ATOMIC_SEQ_CST);
    }
    if (tid <= 0) return 0;
    pid_t self = (pid_t)syscall(SYS_gettid);
    if (tid == self) return 1;
    long r = syscall(SYS_kcmp, tid, self, KCMP_FILES, 0, 0);
    if (r >= 0) return r == 0;
    /* Where kcmp is denied, a fresh eventfd is visible in both tables
     * at the same number only if they are shared. Compare eventfd-id,
     * unique while open. A preexisting wake could have been inherited
     * before the split. Never publish or use a number on missing proof. */
    int fd = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
    if (fd < 0) return 0;
    long long id = task_eventfd_id(self, fd);
    int ok = id >= 0 && id == task_eventfd_id(tid, fd);
    close(fd);
    return ok;
}

/* The fd of this thread's import event, with a use counted in *slot
 * (ev_done after the call), or -1: none, or stale. */
static int ev_use(int *slot)
{
    shim_image();
    int i = import_ref.slot;
    *slot = -1;
    if (i < 0 || !ev_control_table()) return -1;
    int st = __atomic_load_n(&evs[i].st, __ATOMIC_SEQ_CST);
    do {
        if (st & EV_RETIRED) {
            import_ref.slot = -1;
            return -1;
        }
    } while (!__atomic_compare_exchange_n(&evs[i].st, &st, st + 1, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    int fd = __atomic_load_n(&evs[i].gen, __ATOMIC_SEQ_CST) == import_ref.gen ? __atomic_load_n(&evs[i].fd, __ATOMIC_SEQ_CST) : -1;
    if (fd < 0) {
        ev_drop(i);
        import_ref.slot = -1;
        return -1;
    }
    *slot = i;
    GPUSHARE_EV_USE_HOOK(fd);
    return fd;
}
/* Was the event of a use (slot, from ev_use) retired meanwhile? */
static int ev_stale(int slot)
{
    return (__atomic_load_n(&evs[slot].st, __ATOMIC_SEQ_CST) & EV_RETIRED) ||
           __atomic_load_n(&evs[slot].gen, __ATOMIC_SEQ_CST) != import_ref.gen;
}
static void ev_done(int slot) { ev_drop(slot); }

/* Test hook (the host tests define it before including this file):
 * nothing in a build of the library. In ev_retire, after the wake is in
 * place, before its use ends. */
#ifndef GPUSHARE_EV_RETIRE_HOOK
#define GPUSHARE_EV_RETIRE_HOOK() do {} while (0)
#endif
/* "release" (imex_mu): retire event i (see evs); never waits. 0, or -1
 * with errno: a use holds it and its number could not be given the wake
 * (the device file stays there until that use ends). */
static int ev_retire(int i)
{
    int st = __atomic_load_n(&evs[i].st, __ATOMIC_SEQ_CST);
    do {
        if (st & EV_RETIRED) {
            if (!(st & EV_RETRY)) return 0;
            /* The last user is closing it. Never resurrect a use from
             * zero or overwrite a number the application could reuse. */
            if (st == (EV_RETIRED | EV_RETRY)) { errno = EBUSY; return -1; }
        }
    } while (!__atomic_compare_exchange_n(&evs[i].st, &st, (st + 1) | EV_RETIRED, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST));
    /* Retired, with a use held: the number is the shim's until it ends,
     * and every use that can see the wake sees a stale event. */
    int r = 0, e = 0;
    if (st) {  /* uses: a call may be waiting on it */
        int fd = __atomic_load_n(&evs[i].fd, __ATOMIC_SEQ_CST), w = __atomic_load_n(&ev_wake_fd, __ATOMIC_SEQ_CST);
        if (w < 0) r = -1, e = EBADF;
        else if (dup3(w, fd, O_CLOEXEC) < 0) r = -1, e = errno;
        if (r < 0) __atomic_fetch_or(&evs[i].st, EV_RETRY, __ATOMIC_SEQ_CST);
        else if (st & EV_RETRY) __atomic_fetch_and(&evs[i].st, ~EV_RETRY, __ATOMIC_SEQ_CST);
    }
    GPUSHARE_EV_RETIRE_HOOK();
    ev_drop(i);
    errno = e;
    return r;
}

#ifndef GPUSHARE_NVIDIA_DEV  /* the host tests name their own */
#define GPUSHARE_NVIDIA_DEV "/dev/nvidia"
#endif
/* An OS event for client h: a GPU device file, like libcuda's (imex_mu).
 * Its slot in evs, or -1. A slot is free once its event was retired and
 * closed (or never made). */
static int import_event(uint32_t h)
{
    int k = -1;
    for (int i = 0; i < (int)(sizeof(evs) / sizeof(evs[0])); i++) {
        int st = __atomic_load_n(&evs[i].st, __ATOMIC_SEQ_CST);
        if (evs[i].gen && !(st & EV_RETIRED) && evs[i].h == h) return i;
        if (k < 0 && (!evs[i].gen || (st == EV_RETIRED && __atomic_load_n(&evs[i].fd, __ATOMIC_SEQ_CST) < 0))) k = i;
    }
    if (k < 0) return -1;
    if (__atomic_load_n(&ev_wake_fd, __ATOMIC_SEQ_CST) < 0) {
        /* The wake first: "release" then needs no new fd (an app's full
         * table there would leave the device file at the number). */
        int w = eventfd(1, EFD_CLOEXEC | EFD_NONBLOCK);
        if (w < 0) return -1;
        __atomic_store_n(&ev_wake_fd, w, __ATOMIC_SEQ_CST);
    }
    char p[64], t[64] = "";
    DIR *d = opendir("/proc/self/fd");
    struct dirent *e;
    while (d && !t[0] && (e = readdir(d))) {
        snprintf(p, sizeof(p), "/proc/self/fd/%.20s", e->d_name);
        ssize_t k = readlink(p, t, sizeof(t) - 1);
        t[k > 0 ? k : 0] = 0;
        size_t dl = strlen(GPUSHARE_NVIDIA_DEV);
        if (strncmp(t, GPUSHARE_NVIDIA_DEV, dl) || t[dl] < '0' || t[dl] > '9') t[0] = 0;
    }
    if (d) closedir(d);
    int fd = t[0] ? open(t, O_RDWR | O_CLOEXEC) : -1;
    struct rm_os_event ev = { h, 0, (uint32_t)fd, 0 };
    if (fd >= 0 && (real_ioctl(fd, NV_IOC(NV_ESC_ALLOC_OS_EVENT, struct rm_os_event), &ev) != 0 || ev.status)) {
        close(fd);
        fd = -1;
    }
    if (fd < 0) return -1;
    /* A stale reference to slot k counts no use while it is retired; once
     * st is 0 it finds another generation (gen and fd are set first). */
    evs[k].h = h;
    __atomic_store_n(&evs[k].gen, ++evs_gen, __ATOMIC_SEQ_CST);
    __atomic_store_n(&evs[k].fd, fd, __ATOMIC_SEQ_CST);
    __atomic_store_n(&evs[k].st, 0, __ATOMIC_SEQ_CST);
    return k;
}

/* Subscribe on the fd of libcuda's call. A failed open or subscribe
 * leaves the root due for one attempt on its next call (imex_mu). */
static int imex_subscribe(int fd, uint32_t h)
{
    int ch = open(imex_path, O_RDONLY | O_CLOEXEC);
    if (ch < 0) return -1;
    struct rm_subscribe s = { (uint64_t)ch, (uint32_t)-1, 0 };
    struct rm_control c = { h, h, CMD_SUBSCRIBE_IMEX, 0, (uint64_t)(uintptr_t)&s, sizeof(s), 0 };
    int r = real_ioctl(fd, NV_IOC(NV_ESC_RM_CONTROL, struct rm_control), &c);
    close(ch);
    return r || c.status ? -1 : 0;
}

/* In libcuda's ioctl on fd, which names client h: if h is a root client
 * due to be subscribed again (imex_resubscribe), subscribe it on fd now,
 * before the call itself. */
static void imex_due_call(int fd, uint32_t h)
{
    slock(&imex_mu);
    for (unsigned i = 0; i < N_ROOTS && i < n_roots; i++) {
        if (!roots[i].due || roots[i].h != h) continue;
        int r = imex_subscribe(fd, h);
        if (getenv("NVSNAP_GPUSHARE_DEBUG"))
            logf_("IMEX channel '%s': root client %#x %s", imex_path, h, r ? "still pending" : "subscribed again");
        if (!r) {
            roots[i].due = 0;
            __atomic_sub_fetch(&imex_due, 1, __ATOMIC_SEQ_CST);
        }
        break;
    }
    pthread_mutex_unlock(&imex_mu);
}

int ioctl(int fd, unsigned long req, ...)
{
    NOCANCEL;
    va_list ap;
    va_start(ap, req);
    void *arg = va_arg(ap, void *);
    va_end(ap);
    if (!real_ioctl) {
        real_ioctl = (int (*)(int, unsigned long, ...))real_dlsym()(RTLD_NEXT, "ioctl");
    }
    if (arg && __atomic_load_n(&imex_due, __ATOMIC_SEQ_CST) && (req == NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc) ||
                                                                req == NV_IOC(NV_ESC_RM_CONTROL, struct rm_control)))
        imex_due_call(fd, req == NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc) ? ((struct rm_alloc *)arg)->hRoot
                                                                          : ((struct rm_control *)arg)->hClient);
    int es = -1, ev = fd == -1 && ((req >> 8) & 0xff) == 'F' ? ev_use(&es) : -1;
    int r = real_ioctl(ev >= 0 ? ev : fd, req, arg);
    if (ev >= 0) {
        int stale = ev_stale(es);
        ev_done(es);
        if (stale) {  /* retired under it: as libcuda's own call on -1 */
            errno = EBADF;
            return -1;
        }
    }
    if (r || !arg) return r;
    if (req == NV_IOC(NV_ESC_RM_ALLOC, struct rm_alloc)) {
        struct rm_alloc *a = arg;
        /* Importing a fabric handle from another node is signalled on an OS
         * event, a GPU device file libcuda opens once. A driver restore
         * closes it, and libcuda then passes none (-1): the import fails
         * with OBJECT_NOT_FOUND. Give it one of ours and retry. */
        if (a->hClass == NV00F9_MEMORY_FABRIC_IMPORT_V2 && a->status == NV_ERR_OBJECT_NOT_FOUND &&
            a->pAllocParms && ev_control_table()) {
            struct rm_fabric_import *p = (void *)(uintptr_t)a->pAllocParms;
            slock(&imex_mu);
            int slot = import_event(a->hRoot);
            if (slot >= 0) import_ref.slot = slot, import_ref.gen = evs[slot].gen;
            pthread_mutex_unlock(&imex_mu);
            int us = -1, e = slot >= 0 ? ev_use(&us) : -1;
            if (e >= 0) {
                p->pOsEvent = (uint64_t)e;
                a->status = 0;
                r = real_ioctl(fd, req, arg);
                ev_done(us);
                if (r) return r;
            }
        }
        if (!a->status && a->hClass == NV01_ROOT_CLIENT) {
            slock(&imex_mu);
            /* Subscribe a re-created root before the restore re-creates
             * its exports. Account for a pending root the slot replaces. */
            unsigned i = n_roots++ % N_ROOTS;
            int due = imex_path[0] && imex_subscribe(fd, a->hObjectNew) != 0;
            __atomic_add_fetch(&imex_due, due - roots[i].due, __ATOMIC_SEQ_CST);
            roots[i].h = a->hObjectNew;
            roots[i].due = due;
            pthread_mutex_unlock(&imex_mu);
        }
    } else if (req == NV_IOC(NV_ESC_RM_CONTROL, struct rm_control)) {
        struct rm_control *c = arg;
        if (!c->status && c->cmd == CMD_SUBSCRIBE_IMEX && !imex_path[0]) {
            struct rm_subscribe *s = (void *)(uintptr_t)c->params;
            char p[64];
            snprintf(p, sizeof(p), "/proc/thread-self/fd/%d", (int)s->devDescriptor);  /* the caller's table */
            slock(&imex_mu);
            ssize_t k = readlink(p, imex_path, sizeof(imex_path) - 1);
            imex_path[k > 0 ? k : 0] = 0;
            pthread_mutex_unlock(&imex_mu);
        }
    }
    return r;
}

/* 1 with a use counted in *slot (ev_done after the call) when this
 * thread's import event stands in for libcuda's fd -1. */
static int stand_in(struct pollfd *fds, nfds_t n, int *slot)
{
    if (n != 1 || fds[0].fd != -1) return 0;
    int ev = ev_use(slot);
    if (ev < 0) return 0;
    fds[0].fd = ev;
    fds[0].events = POLLIN;
    return 1;
}

/* After a stand-in's call: its use ends. 1 if the event was retired
 * under it: the caller then answers as a poll on fd -1 (no event, the rest
 * of the timeout waited out). */
static int stand_in_end(struct pollfd *fds, int slot)
{
    int e = errno, stale = ev_stale(slot);
    fds[0].fd = -1;
    if (stale) fds[0].revents = 0;
    ev_done(slot);
    errno = e;
    return stale;
}

/* A stand-in's thread cancelled in its wait (poll and ppoll are
 * cancellation points): its use ends, as stand_in_end would end it. */
struct stand_in_c { struct pollfd *fds; int slot; };
static void stand_in_cancel(void *arg)
{
    struct stand_in_c *c = arg;
    if (c->slot < 0) return;
    c->fds[0].fd = -1;
    ev_done(c->slot);
}

static long long mono_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000LL + t.tv_nsec / 1000000;
}

int poll(struct pollfd *fds, nfds_t n, int timeout)
{
    static int (*real)(struct pollfd *, nfds_t, int);
    if (!real) {
        real = (int (*)(struct pollfd *, nfds_t, int))real_dlsym()(RTLD_NEXT, "poll");
    }
    int slot = -1, s = stand_in(fds, n, &slot);
    long long t0 = s ? mono_ms() : 0;
    struct stand_in_c c = { fds, s ? slot : -1 };
    int r;
    pthread_cleanup_push(stand_in_cancel, &c);
    r = real(fds, n, timeout);
    pthread_cleanup_pop(0);
    if (s && stand_in_end(fds, slot) && r >= 0) {
        long long left = timeout < 0 ? -1 : timeout - (mono_ms() - t0);
        r = real(fds, n, left < 0 && timeout >= 0 ? 0 : (int)left);
    }
    return r;
}

int ppoll(struct pollfd *fds, nfds_t n, const struct timespec *ts, const sigset_t *mask)
{
    static int (*real)(struct pollfd *, nfds_t, const struct timespec *, const sigset_t *);
    if (!real) {
        real = (int (*)(struct pollfd *, nfds_t, const struct timespec *, const sigset_t *))real_dlsym()(RTLD_NEXT, "ppoll");
    }
    int slot = -1, s = stand_in(fds, n, &slot);
    long long t0 = s ? mono_ms() : 0;
    struct stand_in_c c = { fds, s ? slot : -1 };
    int r;
    pthread_cleanup_push(stand_in_cancel, &c);
    r = real(fds, n, ts, mask);
    pthread_cleanup_pop(0);
    if (s && stand_in_end(fds, slot) && r >= 0) {
        struct timespec left = { 0, 0 };
        if (ts) {
            long long l = ts->tv_sec * 1000LL + ts->tv_nsec / 1000000 - (mono_ms() - t0);
            if (l > 0) left.tv_sec = l / 1000, left.tv_nsec = (l % 1000) * 1000000;
        }
        r = real(fds, n, ts ? &left : NULL, mask);
    }
    return r;
}

/* After a restore ("load"): the process's root clients are to be
 * subscribed to the channel again, each in the next ioctl of libcuda's
 * that names it (imex_due_call), on that call's fd: the shim holds no fd
 * of libcuda's to subscribe them with now. libcuda's is among them, next
 * to others (NVML's); a stale one is never named again. Nothing to do if
 * libcuda never subscribed. */
static void imex_resubscribe(void)
{
    slock(&imex_mu);
    int due = 0;
    for (unsigned i = 0; imex_path[0] && i < N_ROOTS && i < n_roots; i++) roots[i].due = 1, due++;
    __atomic_store_n(&imex_due, due, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&imex_mu);
}

/* Wrapped functions: real pointer, set from whichever lookup path the
 * application used first (dlsym, cuGetProcAddress or direct linking). */
static __typeof__(&cuMemMap) r_map;
static __typeof__(&cuMemUnmap) r_unmap;
static __typeof__(&cuMemRelease) r_release;
static __typeof__(&cuMemSetAccess) r_set_access;
static __typeof__(&cuMemImportFromShareableHandle) r_import;
static __typeof__(&cuMemExportToShareableHandle) r_export;
static CUresult (*r_gpa2)(const char *, void **, int, cuuint64_t, CUdriverProcAddressQueryResult *);
static CUresult (*r_gpa1)(const char *, void **, int, cuuint64_t);
static __typeof__(&cuMemHostRegister) r_host_reg;
static __typeof__(&cuMemHostUnregister) r_host_unreg;
static __typeof__(&cuMulticastCreate) r_mc_create;
static __typeof__(&cuMulticastAddDevice) r_mc_add;
static __typeof__(&cuMulticastBindMem) r_mc_bind_mem;
static __typeof__(&cuMulticastBindAddr) r_mc_bind_addr;
static __typeof__(&cuMulticastUnbind) r_mc_unbind;
static __typeof__(&cuMemCreate) r_mem_create;

static void *real_of(void **p, const char *name)
{
    if (!*p) *p = cuda_sym(name);
    return *p;
}
#define REAL(p, name) ((__typeof__(p))real_of((void **)&p, name))

/* ── State ───────────────────────────────────────────────────────────── */

/* An import's fd, held by the keeper (kind 'u', see ucopy_keep): never a
 * number in the app's table. */
struct ucopy {
    int kept;      /* 0 = none */
    int slot;      /* the keeper's reference */
    unsigned gen;  /* that keeper's */
    int uerr;      /* not kept because its handoff failed (see unkept_why); 0: not that */
};
static void ucopy_drop(struct ucopy *u);

/* An allocation imported from another process. */
struct imp {
    CUmemGenericAllocationHandle app_h;  /* handle the app knows */
    CUmemGenericAllocationHandle cur_h;  /* live handle (differs after remap) */
    int peer;                            /* exporter pid, 0 = unknown */
    unsigned long long key;              /* exporter's registry id (struct xreg) */
    int app_released;                    /* app called cuMemRelease */
    int released;                        /* dropped by "release" */
    int fab;                             /* shared as a fabric handle (IMEX) */
    /* Exporter not found at import (it exported before mapping): looked up
     * again at "quiesce" by the fabric handle or the keeper's copy of the
     * fd. */
    CUmemFabricHandle fh;
    struct ucopy uc;
    /* The exporter, found at "quiesce", says this is a multicast object:
     * not restorable as an import (see do_quiesce). Kept so that every
     * later "quiesce" refuses too, not only the one that found it. */
    int mc;
    /* Not found, but a process on this node answered busy when asked: it
     * may be the exporter, so the import is not taken for another node's. */
    int unsure;
    /* Mapped only by CUDA IPC opens, and its exporter proved it freed the
     * allocation through cuMemFree (ipc_freed there). CUDA leaves such a
     * mapping undefined, as UCX's cuda_ipc cache keeps it: "remap" maps
     * the dead allocation there instead of the memory, which is gone. */
    int dead_ipc;
};

/* A mapping of an imported allocation. */
struct map {
    CUdeviceptr va;
    size_t size, offset;
    int imp;
    int ipc;  /* opened by w_ipc_open: we own the VA reservation */
    int down; /* unmapped by "release" */
    /* ipc, of a dead_ipc import: the granule of the dead allocation
     * (dead_map) mapped over it, one mapping per granule; 0: none. */
    size_t dead;
    int dead_dev;         /* the device whose dead allocation is mapped there */
    /* Granules unmapped (1) when a failed unmap could not map them all
     * back (dead_unmap): the range is broken, "remap" refuses it, and
     * the app's close unmaps only what is left. NULL: none. */
    unsigned char *gone;
    CUmemAccessDesc acc[MAX_ACC];
    int nacc;
};

/* A mapping of a local allocation (to re-export by VA if needed). */
struct lmap {
    CUdeviceptr va; size_t size; CUmemGenericAllocationHandle h; size_t off;
    int app_rel;  /* the app released its handle (the mapping keeps the memory) */
    int ours;     /* re-created by "load" (see struct xdrop): the shim releases h at unmap */
    /* Kept through a "release" that completed: the checkpoint has its
     * memory, which "load" replaces before exporting it again (see
     * replace_alloc). One "release" saved, or that a failed "release" left
     * alone, exports as it is: a rollback replaces nothing it never dropped. */
    int ckpt;
    int host;     /* created at CU_MEM_LOCATION_TYPE_HOST (see hostcs) */
};
/* A local allocation the shim replaced (see replace_alloc): the app's
 * handle stands for the new one. Also a handle value of ours that the app
 * holds for a driver handle (see "Handle values"); ret: one from
 * cuMemRetainAllocationHandle, so the app may hold the driver's value too.
 * loaded: cur_h is already a handle of this "load" (see xdrop_load_all). */
struct swap { CUmemGenericAllocationHandle app_h, cur_h; int ret; int loaded; };

/* An fd this process exported. Its reference is slot in the keeper's own
 * fd table (gen: that keeper's), never a number in the app's (invariant
 * 9); -1: none (never a dup in the app's table). id 0: the handle h was
 * not mapped yet;
 * w_map assigns the id (NCCL exports symmetric buffers before mapping
 * them). */
struct exp { unsigned long long id; int mc; /* a multicast object */ CUmemGenericAllocationHandle h;
             int slot; unsigned gen;
             int uerr; /* slot -1: its handoff failed (unkept_why); "quiesce" refuses while it lives */
             int rel; /* id 0, and the app released h while a map of it was in the driver (struct pend) */
             unsigned long long agen; /* id 0: h's allocation (agen_of), as handle values are reused */ };
/* A fabric handle this process exported (IMEX): importers identify us by
 * its bytes. Stale after a checkpoint, so dropped by "release". */
struct fexp { CUmemFabricHandle fh; unsigned long long id; int mc; CUmemGenericAllocationHandle h;
              int rel; /* as in struct exp */ unsigned long long agen; };

/* An allocation this process shares, by id. VAs and handle values are
 * reused once freed, so peers re-request exports by id, and an id dies with
 * its allocation: a re-export never hands out a different allocation. */
struct xreg {
    unsigned long long id;
    CUdeviceptr va;                      /* where it is mapped here; 0: see changed */
    CUmemGenericAllocationHandle h;      /* held handle (valloc), else 0 */
    /* The app unmapped it (va 0): the id is never moved to another mapping,
     * and is never exported again. It dies once the app lets go of changed,
     * the allocation's handle (xreg_dead), or cuMemCreate hands the value
     * out again; until then "quiesce" refuses while a peer that resolved
     * the id still maps it (xpeers), or a fabric handle of it exists
     * (another node's importer cannot be asked; shared_refusal). */
    CUmemGenericAllocationHandle changed;
};

#define VEC(T, name) static T *name; static int n_##name, cap_##name

/* Out of memory for the shim's own records. The shim must never end the
 * process it is preloaded into (do no harm): without a record a restore
 * would be corrupt, but the app runs on as it would without the shim. So
 * the app's call goes through, and the process is marked not capturable
 * for good: "quiesce" and "release" refuse ("err not capturable:
 * shim_oom"), and the tool rolls back as for any refusal. A control
 * command that cannot record what it would change reserves first and
 * fails instead (RESERVE). A call whose result is unusable without its
 * record (a handle value of ours after a release, see app_value) is
 * undone and fails with OUT_OF_MEMORY, as the driver's would. */
static int untracked;  /* set once, never cleared */
static char untracked_why[64];
static pthread_mutex_t untracked_mu = PTHREAD_MUTEX_INITIALIZER;
static void start_ctl(void);
static void mark_untracked(const char *what)
{
    slock(&untracked_mu);
    int first = !untracked_why[0];
    if (first) snprintf(untracked_why, sizeof(untracked_why), "%s", what);
    __atomic_store_n(&untracked, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&untracked_mu);
    if (first) logf_("out of memory recording %s: the app goes on, but this process cannot be checkpointed", what);
    /* The refusal needs the control socket: without one the tool takes the
     * process for one that does not take part, and checkpoints it. If it
     * cannot start, that stays so, as for any process (logged in start_ctl).
     * (It takes only its own lock, so callers may hold mu.) */
    start_ctl();
}
/* 1 (reply set) once mark_untracked ran. */
static int refuse_untracked(char *reply, size_t n)
{
    if (!__atomic_load_n(&untracked, __ATOMIC_SEQ_CST)) return 0;
    slock(&untracked_mu);
    snprintf(reply, n, "err not capturable: shim_oom (out of memory recording %s)", untracked_why);
    pthread_mutex_unlock(&untracked_mu);
    return 1;
}
/* Room for k more entries: 0, or -1 (nothing changed) if out of memory. */
#define RESERVE(name, k) ({ int e_ = 0; \
    if (n_##name + (k) > cap_##name) { \
        int c_ = cap_##name ? cap_##name : 16; \
        while (c_ < n_##name + (k)) c_ *= 2; \
        void *p_ = realloc(name, (size_t)c_ * sizeof(*name)); \
        if (p_) name = p_, cap_##name = c_; else e_ = -1; } \
    e_; })
/* Append v: 0, or -1 (not recorded; the process marked) if out of memory. */
#define TRY_PUSH(name, v) ({ int t_ = RESERVE(name, 1); \
    if (t_) mark_untracked(#name); else name[n_##name++] = (v); \
    t_; })
#define PUSH(name, v) ((void)TRY_PUSH(name, v))
#define DEL(name, i) (name[i] = name[--n_##name])

VEC(struct imp, imps);
/* Each cuMemCreate's allocation, by the value it was handed out as (mu):
 * the value is reused once freed, so an id-less export and a map in the
 * driver name their allocation by agen too (a map completing later must
 * not give its id to an earlier allocation's export of the same value). */
struct hgen { CUmemGenericAllocationHandle h; unsigned long long agen; };
VEC(struct hgen, hgens);
static unsigned long long next_agen = 1;
static unsigned long long agen_of(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_hgens; i++) if (hgens[i].h == h) return hgens[i].agen;
    return 0;
}
static void agen_new(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_hgens; i++)
        if (hgens[i].h == h) { hgens[i].agen = next_agen++; return; }
    (void)TRY_PUSH(hgens, ((struct hgen){ h, next_agen++ }));  /* lost: not capturable */
}
VEC(struct map, maps);
VEC(struct lmap, lmaps);
VEC(struct lmap, rets);  /* handles from cuMemRetainAllocationHandle */
/* Driver handles the app has retained (cuMemRetainAllocationHandle), kept
 * until cuMemCreate hands out the value for a new allocation. References
 * are never counted (the driver's count cannot be read): open from a
 * retain to the release of that value; unproven once another retain, or a
 * map or unmap of the allocation, came while one was open. A retain and
 * its release with nothing between (NCCL and UCX register an export so)
 * leave the app's reference as it was (see xd_why_not). */
struct rtn { CUmemGenericAllocationHandle h; int open, unproven; };
VEC(struct rtn, rtns);
/* Driver handles of allocations created at CU_MEM_LOCATION_TYPE_HOST. The
 * driver reports such an allocation as HOST_NUMA node 0, like one created
 * there: only this record tells "load" which it may create at HOST again
 * (see xdrop_load_all). w_map copies it into the lmap, which outlives the
 * app's handle. A mark belongs to the allocation, not to one reference: a
 * release may drop only a reference the app retained, and references are
 * not counted (see struct rtn). So it stays until the value is handed out
 * for a new allocation, and cuMemCreate (w_mem_create) or "load" marks it
 * anew. */
VEC(CUmemGenericAllocationHandle, hostcs);
VEC(struct swap, swaps);
/* cuMemAlloc backed by cuMem (see "CUDA IPC on cuMem"). */
struct valloc {
    CUdeviceptr va; size_t size; CUmemGenericAllocationHandle h; CUdevice dev;
    int dropped;     /* freed by "release" (see valloc_drop); contents in: */
    void *save;      /*   host memory, or */
    struct chunk *chunks;  /* the chunk store, one per STAGE_SIZE */
};
struct chunk { uint64_t h[2]; };  /* content hash; 0 = all zero, not stored */
/* A cuMemFree of a valloc that failed part way (mu): the steps done (1
 * unmapped, 2 released too), so the app's retry does the rest instead of
 * passing the VMM address to the legacy cuMemFree. "quiesce" refuses while
 * one is left: neither a restore nor a "release" can redo half a free. */
struct vfree { CUdeviceptr va; size_t size; CUmemGenericAllocationHandle h; int done; };
VEC(struct vfree, vfrees);
VEC(struct valloc, vallocs);
VEC(struct exp, exps);
VEC(struct fexp, fexps);
/* Fabric handles change across a restore. At "load" the exporter exports
 * again what it shared as fabric handles and lists old -> new ("fabmap");
 * importers of memory exported on other nodes look theirs up in the list
 * merged from all nodes ("remap <file>"). */
struct fabmap { CUmemFabricHandle old, cur; };
VEC(struct fabmap, pubs);   /* ours, since the last "release" */
VEC(struct fabmap, fmap);   /* all nodes', from "remap <file>" */
VEC(struct xreg, xregs);
/* Page-locked host memory (see "Host memory"). */
struct hreg { void *p; size_t size; unsigned flags; int owned; CUdeviceptr dptr; int down; /* unregistered by "release" */ };
VEC(struct hreg, hregs);

/* A multicast object (NCCL NVLS) this process created or imported. The
 * driver restores none: "release" unmaps, unbinds and drops it; "remap"
 * re-creates it (creator) or re-imports it from the creator, and rejoins
 * this process's devices; "resume" binds the memory again and maps it. */
#define MAX_DEV 16
struct mcobj {
    CUmemGenericAllocationHandle app_h, cur_h;
    CUmulticastObjectProp prop;          /* creator: to re-create it */
    int creator, peer;                   /* peer: creator pid (importer) */
    unsigned long long key;              /* id at the creator */
    CUdevice devs[MAX_DEV];              /* added by this process */
    int ndev;
    int app_released, released, dead;    /* dead: app done with it (importers only) */
    int own;                             /* cur_h is ours: re-created or re-imported after the app released it */
    int fab;                             /* imported as a fabric handle */
    CUmemFabricHandle fh;                /* from another node: its handle */
    struct ucopy uc;                     /* creator not found yet: the keeper's copy of the fd */
    int bindop;                          /* a bind or unbind of it is in the driver (see mc_bind) */
};
/* Memory this process bound to a multicast object. */
struct mcbind {
    int mc;
    CUdevice dev;
    size_t mcoff, size;
    unsigned long long flags;
    CUmemGenericAllocationHandle memh;   /* cuMulticastBindMem, else 0 */
    size_t memoff;
    CUdeviceptr addr;                    /* cuMulticastBindAddr */
    int memh_released;                   /* app released memh: retain from ucva */
    CUdeviceptr ucva;
    int unbound;
    int loaded;                          /* memh is already a handle of this "load" (see xdrop_load_all) */
};
VEC(struct mcobj, mcs);
VEC(struct mcbind, mcbinds);
VEC(struct map, mcmaps);  /* .imp: index into mcs */
/* An allocation the app created (cuMemCreate + cuMemMap), shared or not:
 * the driver checkpoint saves it otherwise, into the process's host
 * memory (TensorRT-LLM's KV cache manager v2 maps its whole KV cache this
 * way: tens of GB per rank), and on driver 610 it fails with
 * OUT_OF_MEMORY on some shared ones (a 512 MiB FlashInfer MNNVL workspace
 * in a multi-node vLLM worker). "release" saves it like a valloc and frees
 * it; "load" creates it again at the same VA with the same access. Host
 * memory shared this way (NCCL's SHM transport, between GPUs without P2P)
 * too: the driver checkpoints it but cannot restore it (UNKNOWN). */
struct xdrop {
    CUdeviceptr va; size_t size;
    CUmemGenericAllocationHandle old;
    int app_rel;
    CUmemAllocationProp prop;
    CUmemAccessDesc acc[MAX_DEV + 1]; int na;  /* devices, and the CPU for host memory */
    struct valloc sv;  /* contents, as for a valloc */
    CUmemGenericAllocationHandle nh;  /* "load": the new one */
    int numa;  /* host memory on the NUMA node of the GPU it is copied through (sv.dev): that node, else -1 */
    int host;  /* the app created it at CU_MEM_LOCATION_TYPE_HOST (lmap.host) */
};
VEC(struct xdrop, xdrops);
static unsigned long long next_id = 1;
/* Recursive: UCX's release and rebuild (nvsnap_ucx.c) run with it held, and
 * UCX's memory detection calls CUDA functions this library wraps (e.g.
 * cuMemRetainAllocationHandle) that take it. (The gated wrappers are handed
 * out through cuGetProcAddress only; UCX's direct calls do not meet them.) */
static pthread_mutex_t mu = PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;

/* Registry id for the allocation mapped at va (mu held); 0 (no id: ids
 * start at 1) if out of memory, and the process is marked. */
static unsigned long long xreg_id(CUdeviceptr va, CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_xregs; i++)
        if (xregs[i].va == va) return xregs[i].id;
    if (TRY_PUSH(xregs, ((struct xreg){ .id = next_id, .va = va, .h = h }))) return 0;
    return next_id++;
}

static struct rtn *rtn_of(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_rtns; i++)
        if (rtns[i].h == h) return &rtns[i];
    return NULL;
}

/* The app may hold a retained reference to h: one open, or one whose
 * release could not be paired with its retain. Unsure counts as held. */
static int rtn_held(CUmemGenericAllocationHandle h)
{
    const struct rtn *t = rtn_of(h);
    return t && (t->open || t->unproven);
}

/* A map or unmap of h: an open retain cannot be paired any more. */
static void rtn_moved(CUmemGenericAllocationHandle h)
{
    struct rtn *t = rtn_of(h);
    if (t && t->open) t->unproven = 1;
}

/* cuMemCreate handed out h: a new allocation, whatever the value's old one
 * had (mu held). */
static int imp_live(int i);

/* An import no longer live (imp_live: the app released it, it is mapped
 * nowhere, no map of it is in the driver, and the app may not hold its
 * handle through a retain) is done with: its handle value is forgotten
 * (cur_h 0), so a handle the driver hands out again with that value never
 * stands for it, and the keeper's copy of the exporter's fd, which would
 * pin the exporter's memory, is dropped. The one place an import is done with.
 * Run where any of these can change: an unmap, a release, a map that ends
 * in the driver, a new handle (mu held). */
static void imps_forget(void)
{
    for (int i = 0; i < n_imps; i++) {
        if (!imps[i].cur_h || imp_live(i)) continue;
        ucopy_drop(&imps[i].uc);
        imps[i].cur_h = 0;
    }
}

static void rtn_new(CUmemGenericAllocationHandle h)
{
    for (int i = n_rtns - 1; i >= 0; i--) if (rtns[i].h == h) DEL(rtns, i);
    imps_forget();  /* a value handed out again: any done import's use of it is gone (an unproven retain kept it) */
}

/* A process on this node that resolved one of our export ids over the
 * control socket (whose, whosefab, export, live): it may map the
 * allocation. Once the id dies here (dead), that process may hold the
 * last reference, and its "release" would lose the bytes, so "quiesce"
 * asks it ("maps") and refuses while it may still map it. So it does
 * while the app holds the id's allocation unmapped (changed): the id is
 * never exported again, so a peer that maps it could not import it again
 * after a restore. start: the process's start time (/proc/PID/stat), so
 * that another process given the pid later, or the peer exited and not
 * yet reaped (it maps nothing), is not asked. An importer on another node
 * never asks: see GPUSHARE.md, Requirements and limits. (mu held for all.) */
struct xpeer { unsigned long long id; int pid; int dead; unsigned long long start; };
VEC(struct xpeer, xpeers);

/* pid's state letter and start time; -1 when it has no /proc entry (it
 * is gone, reaped), -2 when the entry cannot be read for another reason.
 * The state is the thread-group leader's: 'Z' with other threads still
 * running (the main thread exited alone) is reported as 'R'. */
static int proc_start(int pid, char *state, unsigned long long *start)
{
    int threads = 0;
    char path[32], line[1024];
    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    FILE *f = fopen(path, "re");
    if (!f) return errno == ENOENT || errno == ESRCH ? -1 : -2;
    int ok = fgets(line, sizeof(line), f) != NULL;
    fclose(f);
    char *p = ok ? strrchr(line, ')') : NULL;  /* the name may hold spaces and parentheses */
    if (!p || sscanf(p + 1, " %c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %*d %*d %*d %*d %d %*d %llu",
                     state, &threads, start) != 3)
        return -2;
    if (*state == 'Z' && threads > 1) *state = 'R';
    return 0;
}

/* Ids of allocations this process exported by CUDA IPC (vallocs) and the
 * app freed through cuMemFree (mem_free): the proof an importer's CUDA IPC
 * mapping of one is a stale one, which CUDA leaves undefined (struct imp,
 * dead_ipc). Bounded: one not recorded is not proven, and refuses. */
/* This process's start time when its control thread started, or at the
 * last "load" (0: unknown): see do_load. */
static unsigned long long self_start;
/* The control thread's read of it failed: whether this process was
 * restored cannot be told (quiesce refuses). */
static int self_start_unread;

#define IPC_FREED_MAX 4096
static unsigned long long ipc_freed[IPC_FREED_MAX];
static int n_ipc_freed;
static int ipc_freed_has(unsigned long long id)
{
    for (int i = 0; i < n_ipc_freed; i++) if (ipc_freed[i] == id) return 1;
    return 0;
}

/* At most this many records. When full (after dropping those of
 * processes that are gone), or out of memory, the records are folded into
 * one per process (xanys): that process may map any export of ours, and
 * "quiesce" asks it which ("ids") and records those again. Nothing is
 * lost, so nothing latches a refusal: a long-lived importer that opens
 * and closes many exports is asked once, then has no records left
 * (invariant 12). */
#define XPEER_MAX 4096
/* dirty: an id it may map died or changed here since it was folded (or
 * one of its records was dead then): only then is it asked, as only dead
 * or changed records are (do_quiesce). */
struct xany { int pid; int dirty; unsigned long long start; };
VEC(struct xany, xanys);
/* The largest "ids" reply: XPEER_MAX ids of 20 digits, each after a
 * space. More ids than XPEER_MAX are answered "err many" (a refusal). */
#define XANY_REPLY (4 + 21 * XPEER_MAX + 1)
/* The longest all asks of folded processes in one quiesce may take
 * before it refuses as busy: below the tool's reply timeout (120 s),
 * with one request (30 s at most) started just before it. */
#define XANY_ASK_SECS 60
static double xany_ask_secs = XANY_ASK_SECS;  /* a test sets its own */
/* A folded record could not be kept (out of memory): a process that may
 * map an id of ours is not known, so every "quiesce" refuses (cold
 * start). Never cleared. */
static int xanys_lost;

/* Every allocation of the importer records, out of memory included,
 * fails closed (no abort): a test builds with its own XREALLOC. */
#ifndef XREALLOC
#define XREALLOC realloc
#endif

static void xany_add(int pid, unsigned long long start, int dirty)
{
    for (int i = 0; i < n_xanys; i++)
        if (xanys[i].pid == pid && xanys[i].start == start) {
            xanys[i].dirty |= dirty;
            return;
        }
    if (n_xanys == cap_xanys) {
        void *p = XREALLOC(xanys, (cap_xanys ? 2 * cap_xanys : 16) * sizeof(*xanys));
        if (!p) {
            if (!xanys_lost) logf_("export importers: out of memory: pid %d's records lost (every quiesce refuses)", pid);
            xanys_lost = 1;
            return;
        }
        xanys = p;
        cap_xanys = cap_xanys ? 2 * cap_xanys : 16;
    }
    xanys[n_xanys++] = (struct xany){ pid, dirty, start };
}

/* An export id died or changed here: a folded process may map it. */
static void xanys_dirty(void)
{
    for (int i = 0; i < n_xanys; i++) xanys[i].dirty = 1;
}

/* Is id one of ours that changed (held unmapped by the app)? */
static int xid_changed(unsigned long long id);
static double secs(void);

/* Record (or refresh) that pid resolved id; start 0 = unknown (asked,
 * never cleared unasked). An id already gone here (a fabric handle record
 * outlives its allocation) is recorded dead, so that it is asked. */
/* Record i's process maps nothing of ours: gone, or exited (a zombie
 * whose threads are all gone maps nothing). by_start: also when its pid
 * names another process now (both start times known and different);
 * only at quiesce, never at the prune: before "load" a restored, live
 * importer's start time differs too (see do_load). Unreadable counts
 * as there (asked). */
static int pid_gone(int pid, unsigned long long was, int by_start)
{
    char st = 0;
    unsigned long long start = 0;
    int ps = proc_start(pid, &st, &start);
    return ps == -1 || (ps == 0 && (st == 'Z' || st == 'X' || (by_start && was && start != was)));
}

static int xpeer_gone(int i, int by_start) { return pid_gone(xpeers[i].pid, xpeers[i].start, by_start); }

/* start: read live from the process at pid when it resolved or named id
 * (never a start time recorded earlier), or 0 (unknown). A record of
 * another start time is another process's: both are kept, so that
 * neither identity is replaced by the other's (the one gone is cleared
 * by its start time, the other asked). Unknown replaces a known one (it
 * is only asked more), and a known one an unknown one (the process at
 * pid now is the only one that can map anything through it). */
static void xpeer_put(unsigned long long id, int pid, unsigned long long start)
{
    int live = 0;
    for (int x = 0; !live && x < n_xregs; x++) live = xregs[x].id == id;
    for (int m = 0; !live && m < n_mcs; m++) live = mcs[m].creator && mcs[m].key == id && !mcs[m].dead;
    for (int i = 0; i < n_xpeers; i++)
        if (xpeers[i].id == id && xpeers[i].pid == pid &&
            (!xpeers[i].start || !start || xpeers[i].start == start)) {
            xpeers[i].start = start;
            if (!live) xpeers[i].dead = 1;
            return;
        }
    if (n_xpeers >= XPEER_MAX)  /* full: first drop the records of processes that are gone */
        for (int i = n_xpeers - 1; i >= 0; i--)
            if (xpeer_gone(i, 0)) DEL(xpeers, i);
    if (n_xpeers >= XPEER_MAX) {  /* still full: one record per process (xanys) */
        logf_("export importers: %d records folded into one per process (asked at quiesce)", n_xpeers);
        for (int i = 0; i < n_xpeers; i++)
            xany_add(xpeers[i].pid, xpeers[i].start, xpeers[i].dead || xid_changed(xpeers[i].id));
        n_xpeers = 0;
    }
    if (n_xpeers == cap_xpeers) {
        void *p = XREALLOC(xpeers, (cap_xpeers ? 2 * cap_xpeers : 16) * sizeof(*xpeers));
        if (!p) {  /* out of memory: this one as a folded record */
            xany_add(pid, start, !live || xid_changed(id));
            return;
        }
        xpeers = p;
        cap_xpeers = cap_xpeers ? 2 * cap_xpeers : 16;
    }
    xpeers[n_xpeers++] = (struct xpeer){ id, pid, !live, start };
}

static void xpeer_add(unsigned long long id, int s)
{
    struct ucred c;
    socklen_t l = sizeof(c);
    char st;
    unsigned long long start = 0;
    if (!id || getsockopt(s, SOL_SOCKET, SO_PEERCRED, &c, &l) != 0 || c.pid <= 0 || c.pid == getpid()) return;
    if (proc_start(c.pid, &st, &start) < 0) start = 0;  /* unknown: asked as before */
    xpeer_put(id, c.pid, start);
}

/* xregs[x] dies: its id is never live here again. */
static void xreg_del(int x)
{
    for (int i = 0; i < n_xpeers; i++) if (xpeers[i].id == xregs[x].id) xpeers[i].dead = 1;
    xanys_dirty();
    DEL(xregs, x);
}

static int xid_changed(unsigned long long id)
{
    for (int x = 0; x < n_xregs; x++) if (xregs[x].id == id && xregs[x].changed) return 1;
    return 0;
}

/* The app let go of h, unmapped (mu held): unless it may hold a retain of
 * it, it holds no reference, and an unmapped id of it dies. */
static void xreg_dead(CUmemGenericAllocationHandle h)
{
    for (int x = n_xregs - 1; !rtn_held(h) && x >= 0; x--)
        if (xregs[x].changed == h) xreg_del(x);
}

/* The allocation at [va, va+size) is going away (mu held). */
static void xreg_kill(CUdeviceptr va, size_t size)
{
    for (int i = n_xregs - 1; i >= 0; i--)
        if (xregs[i].va >= va && xregs[i].va < va + size) xreg_del(i);
}

/* Control thread: app threads may be frozen while holding mu. */
static int lock_ctl(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += 2;
    shim_image();
    return pthread_mutex_timedlock(&mu, &ts);
}

static int fabric_path(void);
static int fexp_lmap(int i);
static CUresult xd_probe(int k, struct xdrop *x, int *save, int *left);
static CUresult replace_check(int k, CUmemAllocationProp *p, char *why, size_t n);

/* Entries are found by the value the app holds, never by cur_h: after a
 * remap, cur_h may equal a stale value the app holds for another entry. */
static int find_imp(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_imps; i++)
        if (!imps[i].app_released && imps[i].app_h == h) return i;
    return -1;
}

/* Forget driver handle h in hostcs; mark it again when host (mu held). A
 * freed handle's value is reused, so each creation sets it anew. */
static void host_mark(CUmemGenericAllocationHandle h, int host)
{
    for (int i = n_hostcs - 1; i >= 0; i--) if (hostcs[i] == h) DEL(hostcs, i);
    if (host) PUSH(hostcs, h);
}

static int host_marked(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_hostcs; i++) if (hostcs[i] == h) return 1;
    return 0;
}

/* The live handle for a local allocation handle of the app (mu held). */
static CUmemGenericAllocationHandle own_h(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_swaps; i++)
        if (swaps[i].app_h == h) return swaps[i].cur_h;
    return h;
}

static int find_mc(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_mcs; i++)
        if (!mcs[i].dead && !mcs[i].app_released && mcs[i].app_h == h) return i;
    return -1;
}

/* The live handle for any handle of the app (mu held). */
static CUmemGenericAllocationHandle real_h(CUmemGenericAllocationHandle h)
{
    int i = find_imp(h), m = i < 0 ? find_mc(h) : -1;
    return i >= 0 ? imps[i].cur_h : m >= 0 ? mcs[m].cur_h : own_h(h);
}

/* ── Driver calls without mu ─────────────────────────────────────────── */

/* A cuMemMap in the driver, which w_map calls without mu (see "Locking").
 * Other app threads may meanwhile release the handle, unmap other memory or
 * join the handle to a multicast object. Each looks here (mu held), so that
 * the outcome is the one it would be had the map been recorded first:
 *   - an import being mapped is in use (imp_live): w_release keeps the fd
 *     that finds its exporter, and w_unmap does not drop its entry. A join
 *     or bind may take it for a multicast object (imp_to_mc) meanwhile: the
 *     map then records its mapping on that object, as if the join had come
 *     first (the calls overlapped, so either order is the app's). A failed
 *     map of an import the app released closes the fd if nothing else
 *     uses the import;
 *   - w_release of a local allocation being mapped sets app_rel here, for
 *     w_map to put in the lmap it records, and marks the allocation's
 *     exports that have no id yet (rel) instead of forgetting them. A map
 *     that saw the release (app_rel) gives the rel exports their id; one
 *     that started after it maps another allocation that got the same
 *     handle value, and takes only exports made since. When the last map
 *     that saw the release fails, the rel exports are forgotten;
 *   - replace_alloc (a peer's export of an allocation the driver will not
 *     export, which also runs with the memory gate open) refuses while a
 *     map or a bind (bind) of the handle is in the driver.
 * Entries of mcs are never removed. cur_h of imps and mcs changes only in
 * "remap" and "load", which run while the memory gate is closed, so never
 * while a wrapper is in it. */
struct pend {
    unsigned long long id;
    CUmemGenericAllocationHandle app_h, h;  /* as the app passed it; the driver's */
    int imp, mc;   /* the import or multicast object (index), else -1: a local allocation */
    int app_rel;   /* a local allocation the app released meanwhile (a bind: memh_released) */
    int bind;      /* mc_bind of local memory h (cuMulticastBindMem), not a map */
    unsigned long long agen;  /* a local allocation: which one (agen_of h when the map began) */
};
VEC(struct pend, pends);
static unsigned long long next_pend = 1;

/* A map and an unmap of overlapping ranges run one at a time, from before
 * their driver call until their record (mu held; as bindop_begin for
 * binds). Otherwise an unmap could record itself between a map's driver
 * call and the map's record, which would then name memory no longer
 * mapped; or a map of a range an unmap just freed could record itself
 * before the unmap's record dropped every entry in the range. Waiting adds
 * no wait the app did not ask for: the driver orders the two calls too. */
struct vop { CUdeviceptr va; size_t size; };
VEC(struct vop, vops);
static pthread_cond_t vop_cv = PTHREAD_COND_INITIALIZER;
static int vop_busy(CUdeviceptr va, size_t size)
{
    for (int k = 0; k < n_vops; k++)
        if (va < vops[k].va + vops[k].size && vops[k].va < va + size) return 1;
    return 0;
}
static void vop_begin(CUdeviceptr va, size_t size)
{
    while (vop_busy(va, size)) pthread_cond_wait(&vop_cv, &mu);
    /* Not recorded (no memory): the call runs unordered, the process is
     * untracked (quiesce refuses), and vop_end finds nothing to drop. */
    (void)TRY_PUSH(vops, ((struct vop){ va, size }));
}
static void vop_end(CUdeviceptr va, size_t size)
{
    for (int k = 0; k < n_vops; k++)
        if (vops[k].va == va && vops[k].size == size) { DEL(vops, k); break; }
    pthread_cond_broadcast(&vop_cv);
}
/* Mappings and joins whose entry was gone when the driver call returned
 * (never expected): "quiesce" refuses, as a restore would miss them. */
static int n_untracked;

/* A map or bind ends its time in the driver: take its pend out, with its
 * app_rel (mu held). 0 if it was never recorded (no memory: TRY_PUSH
 * marked the process untracked, so "quiesce" refuses): the call passes
 * through, and nothing may assume the record exists. */
static int pend_take(unsigned long long id, int *app_rel, unsigned long long *agen)
{
    *app_rel = 0, *agen = 0;
    for (int p = 0; p < n_pends; p++)
        if (pends[p].id == id) {
            *app_rel = pends[p].app_rel, *agen = pends[p].agen;
            DEL(pends, p);
            return 1;
        }
    return 0;
}

/* Is a map of import i in the driver (mu held)? */
static int imp_pending(int i)
{
    for (int k = 0; k < n_pends; k++)
        if (pends[k].imp == i && imps[i].app_h == pends[k].app_h) return 1;
    return 0;
}

/* Is a map in the driver that saw local allocation h (of generation
 * agen: the value may have been reused since) released (mu held)? */
static int released_pending(CUmemGenericAllocationHandle h, unsigned long long agen)
{
    for (int k = 0; k < n_pends; k++)
        if (pends[k].imp < 0 && pends[k].mc < 0 && !pends[k].bind && pends[k].h == h && pends[k].app_rel &&
            pends[k].agen == agen)
            return 1;
    return 0;
}

/* After a driver call without mu: the entry that held (app, h) before it,
 * found by value, index i first (mu held). -1 if none does any more. */
static int imp_at(int i, CUmemGenericAllocationHandle app, CUmemGenericAllocationHandle h)
{
    if (i >= 0 && i < n_imps && imps[i].app_h == app && imps[i].cur_h == h) return i;
    for (i = 0; i < n_imps; i++) if (imps[i].app_h == app && imps[i].cur_h == h) return i;
    return -1;
}

static int mc_at(int m, CUmemGenericAllocationHandle app, CUmemGenericAllocationHandle h)
{
    if (m >= 0 && m < n_mcs && mcs[m].app_h == app && mcs[m].cur_h == h) return m;
    for (m = 0; m < n_mcs; m++) if (mcs[m].app_h == app && mcs[m].cur_h == h) return m;
    return -1;
}

static void entry_gone(const char *what, CUmemGenericAllocationHandle app)
{
    logf_("%s of handle %#llx: its entry is gone; checkpoints of this process are refused", what,
          (unsigned long long)app);
    n_untracked++;
}

/* ── Handle values ───────────────────────────────────────────────────── */

/* "release" frees allocations whose handles the app keeps (imports,
 * multicast objects, shared allocations), and the tables above map those
 * values to the live handles. Driver handles are heap addresses, so the
 * driver may give a freed value to a new allocation: a table entry would
 * then take it (w_map would map the entry's allocation at the app's VA,
 * w_release would free it). So from the first "release" on, the app gets
 * each new handle as a value of ours, from address space reserved for
 * that, which no driver handle can have; swaps, imps and mcs translate it. */
#define PH_SPAN (1UL << 30)
static uintptr_t ph_base, ph_next;
static int virt;  /* set by the first "release" */

/* Does h equal a freed handle the app holds (debug log)? mu held. */
static int stale(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_imps; i++) if (imps[i].app_h == h && imps[i].cur_h != h) return 1;
    for (int i = 0; i < n_mcs; i++) if (mcs[i].app_h == h && mcs[i].cur_h != h) return 1;
    for (int i = 0; i < n_swaps; i++) if (swaps[i].app_h == h) return 1;
    return 0;
}

/* The value to give the app for its new driver handle h (mu held): h
 * itself before the first "release", else one of ours, which the caller
 * records. */
static CUmemGenericAllocationHandle app_value(CUmemGenericAllocationHandle h)
{
    if (!virt) return h;
    if (!ph_base) {
        void *p = mmap(NULL, PH_SPAN, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (p == MAP_FAILED) {
            logf_("reserving handle values: %s; new handles go to the app as is", strerror(errno));
            virt = 0;
            return h;
        }
        ph_base = ph_next = (uintptr_t)p;
    }
    if (ph_next == ph_base + PH_SPAN) ph_next = ph_base;  /* after 2^30 handles */
    CUmemGenericAllocationHandle v = ph_next++;
    if (getenv("NVSNAP_GPUSHARE_DEBUG") && stale(h))
        logf_("new handle %#llx has a freed handle's value; the app gets %#llx",
              (unsigned long long)h, (unsigned long long)v);
    return v;
}

static const char *errstr(CUresult r);

/* mu held, context current. */
static CUresult mc_recreate(struct mcobj *m)
{
    CUmemGenericAllocationHandle h;
    /* Without an IMEX channel subscription (see "IMEX channel"), fabric is
     * refused: importers on this node re-import as POSIX fds. */
    CUmulticastObjectProp p = m->prop;
    CUresult r = REAL(r_mc_create, "cuMulticastCreate")(&h, &p);
    if (r == CUDA_ERROR_NOT_PERMITTED && (p.handleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) {
        p.handleTypes &= ~CU_MEM_HANDLE_TYPE_FABRIC;
        r = REAL(r_mc_create, "cuMulticastCreate")(&h, &p);
    }
    if (r != CUDA_SUCCESS) { logf_("cuMulticastCreate: %s", errstr(r)); return r; }
    for (int d = 0; r == CUDA_SUCCESS && d < m->ndev; d++)
        if ((r = REAL(r_mc_add, "cuMulticastAddDevice")(h, m->devs[d])) != CUDA_SUCCESS)
            logf_("cuMulticastAddDevice(dev %d): %s", m->devs[d], errstr(r));
    if (r != CUDA_SUCCESS) return r;
    m->cur_h = h;
    m->released = 0;
    m->own = m->app_released;
    return CUDA_SUCCESS;
}

/* Fabric handles travel as hex text. */
static void hex_encode(const unsigned char *b, size_t n, char *out)
{
    for (size_t i = 0; i < n; i++) sprintf(out + 2 * i, "%02x", b[i]);
}

static int hex_decode(const char *in, unsigned char *b, size_t n)
{
    for (size_t i = 0; i < n; i++) {
        unsigned v;
        if (sscanf(in + 2 * i, "%2x", &v) != 1) return -1;
        b[i] = v;
    }
    return 0;
}

/* ── Messages ─────────────────────────────────────────────────────────── */

static int msg_send(int s, const char *txt, int fd)
{
    char cbuf[CMSG_SPACE(sizeof(int))] = {0};
    struct iovec iov = { (void *)txt, strlen(txt) + 1 };
    struct msghdr m = { .msg_iov = &iov, .msg_iovlen = 1 };
    if (fd >= 0) {
        m.msg_control = cbuf;
        m.msg_controllen = sizeof(cbuf);
        struct cmsghdr *c = CMSG_FIRSTHDR(&m);
        c->cmsg_level = SOL_SOCKET;
        c->cmsg_type = SCM_RIGHTS;
        c->cmsg_len = CMSG_LEN(sizeof(int));
        memcpy(CMSG_DATA(c), &fd, sizeof(int));
    }
    return sendmsg(s, &m, MSG_NOSIGNAL) > 0 ? 0 : -1;
}

static int msg_recv(int s, char *buf, size_t n, int *fd)
{
    char cbuf[CMSG_SPACE(sizeof(int))];
    struct iovec iov = { buf, n - 1 };
    struct msghdr m = { .msg_iov = &iov, .msg_iovlen = 1, .msg_control = cbuf, .msg_controllen = sizeof(cbuf) };
    ssize_t r = recvmsg(s, &m, MSG_CMSG_CLOEXEC);
    if (r <= 0) return -1;
    buf[r] = 0;
    if (m.msg_flags & MSG_CTRUNC) logf_("recvmsg: control data truncated (fd dropped)");
    if (fd) {
        *fd = -1;
        struct cmsghdr *c = CMSG_FIRSTHDR(&m);
        if (c && c->cmsg_type == SCM_RIGHTS) memcpy(fd, CMSG_DATA(c), sizeof(int));
    }
    return 0;
}

static int sock_addr(int pid, struct sockaddr_un *a)
{
    memset(a, 0, sizeof(*a));
    a->sun_family = AF_UNIX;
    int n = snprintf(a->sun_path + 1, sizeof(a->sun_path) - 1, GPUSHARE_SOCK_FMT, pid);
    return offsetof(struct sockaddr_un, sun_path) + 1 + n;
}

/* Abstract sockets have no permissions: anything in the network namespace
 * (a sidecar; with hostNetwork, the whole node) can connect or bind a name.
 * As a server (pid 0), accept a peer that runs as root or as us and is in
 * our pid namespace (pid 0 here: a sidecar or a host process). As a
 * client, talk only to process pid itself, never to whoever bound its name. */
static int peer_ok(int s, int pid)
{
    struct ucred c;
    socklen_t l = sizeof(c);
    if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &c, &l) != 0) return 0;
    if (pid ? c.pid == pid : c.pid != 0 && (c.uid == 0 || c.uid == geteuid())) return 1;
    logf_("control socket: refused peer pid %d uid %u%s", c.pid, c.uid, pid ? " (expected the socket's owner)" : "");
    return 0;
}

/* One request/reply to another process's control thread. Each control
 * thread serves one request at a time, so every step is bounded:
 * SO_SNDTIMEO also bounds connect(), which otherwise waits forever once the
 * peer's accept queue is full. */
/* *owner (may be NULL): set when the socket's owner is pid (peer_ok), so a
 * failure after that is the owner's silence, not a stranger's socket. */
static int request_owned(int pid, const char *txt, int fd_in, char *reply, size_t n, int *fd_out, int *owner)
{
    struct sockaddr_un a;
    socklen_t len = sock_addr(pid, &a);
    int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    struct timeval tv = { 30, 0 };
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int ok = s >= 0 && connect(s, (struct sockaddr *)&a, len) == 0 && peer_ok(s, pid);
    if (owner) *owner = ok;
    int rc = (ok && msg_send(s, txt, fd_in) == 0 && msg_recv(s, reply, n, fd_out) == 0) ? 0 : -1;
    if (s >= 0) close(s);
    return rc;
}

static int request(int pid, const char *txt, int fd_in, char *reply, size_t n, int *fd_out)
{
    return request_owned(pid, txt, fd_in, reply, n, fd_out, NULL);
}

static CUresult export_id(unsigned long long id, int fab, int *fd, CUmemFabricHandle *fh);
static CUresult valloc_drop(struct valloc *v);
static CUresult valloc_restore(struct valloc *v);
static CUresult xdrop_save_all(int *nx, size_t *nb);
static void do_plan(char *reply, size_t n);
static const char *xd_why_not(int k);
/* Eligible allocations xdrop_save_all left by location (last "release"):
 * HOST or HOST_NUMA_CURRENT, and HOST_NUMA that no device maps. */
static int xd_left_host, xd_left_numa;
static size_t xd_left_host_b, xd_left_numa_b;
static CUresult xdrop_load_all(int *nx, size_t *nb, char *reply, size_t n);
static void stage_put(void);
#define STAGE_SIZE (64UL << 20)
static void *stage;           /* pinned staging buffer for the chunk store */
static char store[400];       /* chunk store directory (see valloc_drop) */
static char cache[400];       /* optional node-local cache of the store (same layout) */
static FILE *chunk_list;      /* this checkpoint's chunks, for accounting/GC */
static size_t st_written, st_dedup, st_zero, st_hit, st_miss;
static __typeof__(&cuMemAllocHost) r_alloc_host;
static __typeof__(&cuMemFreeHost) r_free_host;

/* Fetch a fresh export of `key` from its exporter and import it, as an fd
 * or (fab) a fabric handle. On failure rep holds the peer's reply. Our own
 * exports (an app importing its own handle) are taken directly: mu is held. */
static CUresult fetch_import(int peer, unsigned long long key, int fab, CUmemGenericAllocationHandle *h,
                             char *rep, size_t n)
{
    char req[64];
    int fd = -1;
    CUmemFabricHandle fh;
    if (peer == getpid()) {
        CUresult e = export_id(key, fab, &fd, &fh);
        if (e == CUDA_SUCCESS) {
            snprintf(rep, n, "ok ");  /* the fabric handle is already in fh */
        } else {
            snprintf(rep, n, e == CUDA_ERROR_NOT_FOUND ? "err gone" : "err export: %s", errstr(e));
        }
    } else {
        snprintf(req, sizeof(req), "%s %llu", fab ? "exportfab" : "export", key);
        if (request(peer, req, -1, rep, n, &fd) < 0) {
            snprintf(rep, n, "err no reply");
            return CUDA_ERROR_INVALID_HANDLE;
        }
    }
    CUresult r = CUDA_ERROR_INVALID_HANDLE;
    if (strncmp(rep, "ok", 2)) {
        /* rep explains */
    } else if (fab) {
        if (peer == getpid() || hex_decode(rep + 3, fh.data, sizeof(fh.data)) == 0)
            r = REAL(r_import, "cuMemImportFromShareableHandle")(h, &fh, CU_MEM_HANDLE_TYPE_FABRIC);
        else snprintf(rep, n, "err bad fabric handle");
    } else if (fd >= 0) {
        r = REAL(r_import, "cuMemImportFromShareableHandle")(h, (void *)(uintptr_t)fd, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    } else {
        snprintf(rep, n, "err no fd");
    }
    if (fd >= 0) close(fd);
    if (r == CUDA_SUCCESS) rtn_new(*h);  /* a new handle (mu held), as at w_import */
    return r;
}

/* Re-import what was shared as a fabric handle as a fabric handle again
 * (see "IMEX channel"), and as a POSIX fd if that fails: memory created
 * with fabric handles also allows fds (see w_mem_create). */
static CUresult refetch(int peer, unsigned long long key, int fab, CUmemGenericAllocationHandle *h,
                        char *rep, size_t n)
{
    CUresult r = fetch_import(peer, key, fab, h, rep, n);
    if (r != CUDA_SUCCESS && fab && strncmp(rep, "err gone", 8)) {
        logf_("re-import id %llu from pid %d as fabric: %s (%s); trying fd", key, peer, errstr(r), rep);
        r = fetch_import(peer, key, 0, h, rep, n);
    }
    return r;
}

/* ── CUDA helpers for the control thread ─────────────────────────────── */

/* Push an active primary context (VMM calls need one); returns its device. */
static int push_any_ctx(void)
{
    int n = 0;
    if (CU(cuDeviceGetCount, &n) != CUDA_SUCCESS) return -1;
    for (int d = 0; d < n; d++) {
        unsigned flags; int active = 0; CUcontext c;
        if (CU(cuDevicePrimaryCtxGetState, d, &flags, &active) == CUDA_SUCCESS && active &&
            CU(cuDevicePrimaryCtxRetain, &c, d) == CUDA_SUCCESS) {
            CU(cuCtxPushCurrent, c);
            return d;
        }
    }
    return -1;
}

static void pop_ctx(int dev)
{
    CUcontext c;
    if (dev < 0) return;
    CU(cuCtxPopCurrent, &c);
    CU(cuDevicePrimaryCtxRelease, dev);
}

/* Push dev's primary context (pop_ctx undoes it): a process may drive
 * several GPUs, and an allocation is copied on its own device. */
static int push_dev_ctx(CUdevice dev)
{
    CUcontext c;
    if (CU(cuDevicePrimaryCtxRetain, &c, dev) != CUDA_SUCCESS) return -1;
    if (CU(cuCtxPushCurrent, c) == CUDA_SUCCESS) return dev;
    CU(cuDevicePrimaryCtxRelease, dev);
    return -1;
}

/* Host NUMA node by GPU UUID, from nvsnap-gpu-suspend ("numa"): after a
 * restore onto other GPUs the driver still describes a device as the one
 * captured, so only a process started fresh can tell the node of the GPU
 * each device now is. Both the captured GPU's UUID and the new one's map
 * to the new node. */
struct gnuma { CUuuid u; int numa; };
static struct gnuma gnumas[4 * MAX_DEV];
static int n_gnumas;

/* "numa <uuid hex> <node>". */
static void do_numa(char *reply, size_t n, const char *arg)
{
    struct gnuma g;
    if (strlen(arg) < 2 * sizeof(g.u.bytes) + 2 || hex_decode(arg, (unsigned char *)g.u.bytes, sizeof(g.u.bytes)) ||
        sscanf(arg + 2 * sizeof(g.u.bytes), " %d", &g.numa) != 1) {
        snprintf(reply, n, "err usage: numa <uuid hex> <node>");
        return;
    }
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    int i = 0;
    while (i < n_gnumas && memcmp(gnumas[i].u.bytes, g.u.bytes, sizeof(g.u.bytes))) i++;
    if (i == n_gnumas && n_gnumas == (int)(sizeof(gnumas) / sizeof(gnumas[0]))) {
        snprintf(reply, n, "err numa: table full");
    } else {
        gnumas[i] = g;
        if (i == n_gnumas) n_gnumas++;
        snprintf(reply, n, "ok");
    }
    pthread_mutex_unlock(&mu);
}

/* PCI bus ID by GPU UUID, from nvsnap-gpu-suspend ("gpubus"), for the
 * same reason as the NUMA node: libnvsnap_ibv matches RDMA devices by
 * their PCIe place relative to the GPUs (see ibv_gpus). */
struct gbus { CUuuid u; char bus[32]; };
static struct gbus gbuses[4 * MAX_DEV];
static int n_gbuses;

/* "gpubus <uuid hex> <PCI bus id>". */
static void do_gpubus(char *reply, size_t n, const char *arg)
{
    struct gbus g;
    const char *b = arg + 2 * sizeof(g.u.bytes);
    if (strlen(arg) < 2 * sizeof(g.u.bytes) + 2 || hex_decode(arg, (unsigned char *)g.u.bytes, sizeof(g.u.bytes)) ||
        *b != ' ' || !b[1] || strlen(b + 1) >= sizeof(g.bus) || strspn(b + 1, "0123456789abcdefABCDEF:.") != strlen(b + 1)) {
        snprintf(reply, n, "err usage: gpubus <uuid hex> <PCI bus id>");
        return;
    }
    snprintf(g.bus, sizeof(g.bus), "%s", b + 1);
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    int i = 0;
    while (i < n_gbuses && memcmp(gbuses[i].u.bytes, g.u.bytes, sizeof(g.u.bytes))) i++;
    if (i == n_gbuses && n_gbuses == (int)(sizeof(gbuses) / sizeof(gbuses[0]))) {
        snprintf(reply, n, "err gpubus: table full");
    } else {
        gbuses[i] = g;
        if (i == n_gbuses) n_gbuses++;
        snprintf(reply, n, "ok");
    }
    pthread_mutex_unlock(&mu);
}

/* The host NUMA node of GPU ordinal dev, or -1 when unknown. */
static int dev_numa(int dev)
{
    CUdevice d;
    CUuuid u;
    int numa = -1;
    if (dev < 0 || CU(cuDeviceGet, &d, dev) != CUDA_SUCCESS) return -1;
    if (CU(cuDeviceGetUuid, &u, d) == CUDA_SUCCESS)
        for (int i = 0; i < n_gnumas; i++)
            if (!memcmp(gnumas[i].u.bytes, u.bytes, sizeof(u.bytes))) return gnumas[i].numa;
    if (CU(cuDeviceGetAttribute, &numa, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, d) != CUDA_SUCCESS) return -1;
    return numa;
}

/* Wait for all work on every active primary context. */
static CUresult sync_all(void)
{
    int n = 0;
    CUresult r = CU(cuDeviceGetCount, &n);
    for (int d = 0; r == CUDA_SUCCESS && d < n; d++) {
        unsigned flags; int active = 0; CUcontext c;
        if (CU(cuDevicePrimaryCtxGetState, d, &flags, &active) != CUDA_SUCCESS || !active) continue;
        if (CU(cuDevicePrimaryCtxRetain, &c, d) != CUDA_SUCCESS) continue;
        CU(cuCtxPushCurrent, c);
        r = CU(cuCtxSynchronize);
        CU(cuCtxPopCurrent, &c);
        CU(cuDevicePrimaryCtxRelease, d);
    }
    return r;
}

/* sync_all() with a timeout. With the app frozen, work on the GPU can wait
 * forever for work a frozen thread has not launched yet (e.g. the matching
 * NCCL kernel of a peer). Then "release" reports busy; the tool thaws the
 * app and retries. The sync keeps running in its own thread meanwhile. */
static pthread_mutex_t sync_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t sync_cv = PTHREAD_COND_INITIALIZER;
static int sync_running, sync_done;
static CUresult sync_res;
/* Bumped when a launch passes a closed launch gate ("step") and returns:
 * a sync started before then may not cover that launch. */
static unsigned long launch_gen;
static unsigned long sync_gen;  /* launch_gen when the running sync started */

static void wc_thread_init(void);

static pid_t sync_tid;  /* the running sync thread (one at a time), 0 none: "tids" */

static void *sync_main(void *arg)
{
    wc_thread_init();  /* the tool must not freeze it: "tids" names it */
    __atomic_store_n(&sync_tid, (pid_t)syscall(SYS_gettid), __ATOMIC_SEQ_CST);
    CUresult r = sync_all();
    __atomic_store_n(&sync_tid, 0, __ATOMIC_SEQ_CST);  /* before it exits: its tid is not reused before */
    slock(&sync_mu);
    sync_res = r;
    sync_running = 0;
    sync_done = 1;
    pthread_cond_broadcast(&sync_cv);
    pthread_mutex_unlock(&sync_mu);
    return arg;
}

/* A finished result is used while no launch has gone through since its
 * sync started ("poll"). fresh ("quiesce"): only a sync that starts now
 * counts, since copies and memsets do not bump launch_gen; bumping it here
 * makes an earlier result, or a sync still running, stale. */
static int timed_sync(int ms, CUresult *r, int fresh)
{
    struct timespec ts;
    clock_gettime(CLOCK_REALTIME, &ts);
    ts.tv_sec += ms / 1000;
    ts.tv_nsec += (ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
    slock(&sync_mu);
    int done;
    if (fresh) __atomic_add_fetch(&launch_gen, 1, __ATOMIC_SEQ_CST);
    for (;;) {
        if (!sync_running && !sync_done) {
            pthread_t t;
            sync_gen = __atomic_load_n(&launch_gen, __ATOMIC_SEQ_CST);
            sync_running = pthread_create(&t, NULL, sync_main, NULL) == 0;
            if (sync_running) pthread_detach(t);
            else { sync_done = 1; sync_res = CUDA_ERROR_OPERATING_SYSTEM; }
        }
        while (!sync_done && pthread_cond_timedwait(&sync_cv, &sync_mu, &ts) == 0) {}
        done = sync_done;
        /* A launch went through after this sync started: sync again. */
        if (!done || sync_gen == __atomic_load_n(&launch_gen, __ATOMIC_SEQ_CST)) break;
        sync_done = 0;
    }
    if (done) { *r = sync_res; sync_done = 0; }
    pthread_mutex_unlock(&sync_mu);
    return done ? 0 : -1;
}

static const char *errstr(CUresult r)
{
    const char *s = "?";
    CU(cuGetErrorName, r, &s);
    return s;
}

static int n_legacy;  /* imports through the driver's own CUDA IPC */

/* ── Gates ─────────────────────────────────────────────────────────────── */

/* Two gates hold the app's CUDA calls during a checkpoint. "quiesce" closes
 * the launch gate (kernels, graphs) and drains the GPU, then closes the
 * memory gate (copies, memsets, stream memory operations, allocations) and
 * drains again.
 * Copies wait for the drain to finish before they are held: NCCL's proxy
 * thread issues copies that its kernels in flight need to complete. */
struct gate { int closed, inflight, waiting, pass; };
static struct gate lgate, mgate;
static pthread_mutex_t gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t gate_cv = PTHREAD_COND_INITIALIZER;
#define gated (lgate.closed)

/* Set on the control thread (ctl_main), the thread that opens the gates: a
 * CUDA call it makes through a wrapper never waits at one. The memory gate
 * holds cuMemRetainAllocationHandle and allocations from "quiesce" until
 * "resume", and a library the control thread drives at "load" (UCX's
 * memory registration retains handles) would otherwise wait for good. */
static __thread int ctl_thread;

/* ── fd identity: the keeper (invariant 9) ────────────────────────────── *
 * The shim tells "this fd is that export" (void, whose, self-import) and
 * "this number is still NCCL's verbs file" (rdma_scan) with kcmp against a
 * reference to the file. A reference in the fd table the app shares can be
 * closed and its number reused by the app. So the references are kept by
 * a thread whose fd table is its own (GPUSHARE_KEEPER_THREAD), and nothing
 * of the keeper's is ever in the app's table: no socket, no pidfd, no dup.
 *
 * - The keeper's first act is close_range(0, ~0, CLOSE_RANGE_UNSHARE) (or
 *   unshare(CLONE_FILES) and closing every fd): an empty table of its own.
 *   It then opens a pidfd of this process there.
 * - An app thread asks it in memory (kqs under kqmu, a condition variable
 *   each way; kmu: one handoff at a time) and waits a bounded time (see
 *   keep_fd). The keeper takes its own copy of the app's fd with
 *   pidfd_getfd, by a number the asker holds and has not handed to the app
 *   yet (see keep_take), and answers with its number in its own table (the
 *   slot). Where pidfd_getfd is missing or denied, a short-lived detached
 *   thread with a copy of the app's table of its own sends it over a
 *   socket made there (keep_sock): no socket is ever in the app's table
 *   either.
 * - Any thread compares with kcmp(its tid, the keeper's tid, KCMP_FILE,
 *   fd, slot). Only the keeper closes a reference.
 * - "void" (frozen, after a release) points the app's copies at /dev/null
 *   and tells the keeper (KQ_C) to drop them all and exit, before the
 *   checkpoint: CRIU records one fd table per process.
 *
 * kcmp is probed when the keeper starts. Denied there (a seccomp profile
 * without it): nothing is voided and NCCL's numbers are skipped by number,
 * as before (fd-identity-unverified); an export compares as not ours. One
 * that worked and errors later: unproven, refused.
 *
 * The keeper's state (kstate, set under ksmu at every transition, which is
 * never held across I/O): KS_NONE, none yet (or "void" dropped it); KS_UP;
 * KS_BROKEN: it could not start (no thread, no table of its own, no
 * pidfd_getfd, not up in 2 s), died, hung, or could not take a reference
 * it was handed, so the app's copies of its exports cannot be told. (A
 * sender's failure is not the keeper's: only its object is unkept, see
 * keep_fd.) No reference is then kept in
 * the app's table instead. quiesce and an unarmed "void" refuse KS_BROKEN,
 * or an UP keeper that fails its health check, before anything is
 * released. */
#ifndef CLOSE_RANGE_UNSHARE
#define CLOSE_RANGE_UNSHARE (1U << 1)
#endif
#ifndef SYS_close_range
#define SYS_close_range 436
#endif
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434  /* the same on every architecture */
#endif
#ifndef SYS_pidfd_getfd
#define SYS_pidfd_getfd 438
#endif
#define GPUSHARE_FD_KEEPER 1
/* The calling thread's id (glibc before 2.30 has no gettid()). */
static pid_t ktid(void) { return (pid_t)syscall(SYS_gettid); }
struct kref { int slot; char kind; /* 'e' an export, 'r' a verbs file */ };
VEC(struct kref, krefs);           /* the keeper's references: klmu */
/* kmu: one handoff or drop at a time (app threads; the control thread
 * waits at most 2 s, as a frozen app thread may hold it). klmu: krefs,
 * taken only by the keeper and the control thread, which are never
 * frozen, for list operations only. */
static pthread_mutex_t kmu = PTHREAD_MUTEX_INITIALIZER, klmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_t keep_thr;
static pid_t keep_tid;             /* 0: no keeper */
static unsigned long long keep_st; /* keep_tid's start time: the tid alone may be reused */
enum { KS_NONE, KS_UP, KS_BROKEN };
static int kstate;                 /* ksmu */
static pthread_mutex_t ksmu = PTHREAD_MUTEX_INITIALIZER;
static unsigned keep_gen;          /* bumped at each keeper's start */
static int kcmp_state;             /* 1: kcmp worked at this keeper's start; -1: denied there */
static int kcmp_errno;
static int void_armed;             /* a full or partial "release" needs "void" */

struct ld64 { unsigned long long ino; long long off; unsigned short reclen; unsigned char type; char name[]; };

static const char *const kstate_name[] = { "none", "up", "broken" };

/* A transition of the keeper's state (logged with why). KS_BROKEN stays
 * (every later quiesce and "void" refuse) until a fork child starts over
 * (KS_NONE); a successful "void" leaves KS_NONE. */
static void kset(int to, const char *why)
{
    slock(&ksmu);
    int from = kstate;
    if (from != KS_BROKEN || to == KS_NONE) kstate = to;
    int now = kstate;
    pthread_mutex_unlock(&ksmu);
    if (now != from && why) logf_("fd identity: keeper %s -> %s: %s", kstate_name[from], kstate_name[now], why);
}
static int kget(void)
{
    slock(&ksmu);
    int k = kstate;
    pthread_mutex_unlock(&ksmu);
    return k;
}

/* tid's start time (clock ticks since boot), from /proc/self/task: 0 when
 * it is not a thread of this process. */
static unsigned long long task_start(pid_t tid)
{
    char p[64], b[512];
    snprintf(p, sizeof(p), "/proc/self/task/%d/stat", (int)tid);
    int fd = tid > 0 ? open(p, O_RDONLY | O_CLOEXEC) : -1;
    if (fd < 0) return 0;
    ssize_t k = read(fd, b, sizeof(b) - 1);
    close(fd);
    if (k <= 0) return 0;
    b[k] = 0;
    char *q = strrchr(b, ')');
    unsigned long long st = 0;
    /* After the comm: state is field 3, starttime field 22. */
    if (q && sscanf(q + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %*d %*d %*d %*d %*d %*d %llu", &st) != 1)
        st = 0;
    return st;
}

/* The keeper is the thread it was: its tid, at the start time it had. */
static int keeper_is_it(void)
{
    pid_t kt = __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST);
    return kt && keep_st && task_start(kt) == keep_st;
}

/* Close every number in this thread's own table (one it unshared): 0, or
 * -1. */
static int own_table_close(void)
{
    if (syscall(SYS_close_range, 0U, ~0U, 0U) == 0) return 0;
    for (int closed = 1; closed;) {  /* closing while listing may skip entries: until a pass closes none */
        closed = 0;
        int d = open("/proc/thread-self/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (d < 0) return -1;
        char buf[4096];
        long n;
        while ((n = syscall(SYS_getdents64, d, buf, sizeof(buf))) > 0)
            for (long o = 0; o < n;) {
                struct ld64 *e = (struct ld64 *)(buf + o);
                o += e->reclen;
                int fd = atoi(e->name);
                if (e->name[0] != '.' && fd != d) close(fd), closed = 1;
            }
        close(d);
        if (n < 0) return -1;
    }
    return 0;
}

/* In the keeper: an fd table of its own, empty. close_range(0, ~0,
 * UNSHARE) copies none of the app's numbers (none below 0), so it closes
 * no copy of an app's file (whose flush could block: FUSE, NFS). */
static int keep_unshare(void)
{
    if (syscall(SYS_close_range, 0U, ~0U, CLOSE_RANGE_UNSHARE) == 0) return 0;
    if (unshare(CLONE_FILES)) return -1;  /* before 5.9: needs CAP_SYS_ADMIN under RuntimeDefault */
    return own_table_close();
}

/* In a handoff's sender: a copy of the app's table, nothing closed (a
 * close_range with UNSHARE over a range above every number copies the
 * numbers below it and closes none). The copy is closed later
 * (own_table_close), with nothing of the app's waiting on it. */
static int ksend_unshare(void)
{
    if (syscall(SYS_close_range, (unsigned)INT_MAX, ~0U, CLOSE_RANGE_UNSHARE) == 0) return 0;
    return unshare(CLONE_FILES) ? -1 : 0;
}

static void kref_close_all(void)
{
    slock(&klmu);
    for (int i = 0; i < n_krefs; i++) close(krefs[i].slot);
    n_krefs = 0;
    pthread_mutex_unlock(&klmu);
}

/* Requests to the keeper are in memory (kqmu): nothing of the keeper's is
 * in the app's fd table, where an app thread could close or replace it.
 * Two queues of one request each: KQ_H, handoffs and drops from app
 * threads (one at a time: kmu); KQ_C, the control thread's "ping" and
 * "exit". A request is seq (64 bits, never reused); the keeper sets taken,
 * then done with res, and an asker takes only the answer to its own seq. The
 * asker waits a bounded time (for kqmu too) and is "waiting" on seq until
 * it returns: a reference the keeper takes for a handoff nobody waits for
 * any more is dropped, and a drop given up before the keeper took it is
 * kept in kdrops for the keeper to do (none is left unknown). */
enum { KQ_KEEP = 1, KQ_KEEP_S, KQ_DROP, KQ_PING, KQ_EXIT, KQ_WHOSE };
enum { KQ_H, KQ_C };
#define KR_SOCKET (-3)  /* KQ_KEEP: no pidfd_getfd copy; hand it over the keeper's socket */
struct kq {
    int op, num, res;
    pid_t tid;
    char kind;
    unsigned long long seq, taken, done, waiting;
    unsigned long long hid;  /* KQ_KEEP_S: the handoff's generation (khand_gen) */
};
static struct kq kqs[2];
/* Socket handoffs: each one's generation (never reused: 64 bits, only
 * counted up), sent with its file; the keeper takes only the one its asker
 * waits for. A sender too late for its asker sends a file nobody waits
 * for: the keeper closes it and counts it in khand_stale (it writes no
 * log: no fd of the app's). */
static unsigned long long khand_gen, khand_stale;
static pthread_mutex_t kqmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t kq_work, kq_done;  /* CLOCK_MONOTONIC (kq_init) */
static void kq_init(void)
{
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&kq_work, &ca);
    pthread_cond_init(&kq_done, &ca);
    pthread_condattr_destroy(&ca);
}
static pthread_once_t kq_once = PTHREAD_ONCE_INIT;
/* Slots whose drop was given up before the keeper took it (kdmu: its own
 * lock, held only to add one or to take the list, so a drop is kept even
 * when kqmu could not be had). Lost (no memory): not capturable. */
VEC(int, kdrops);
static pthread_mutex_t kdmu = PTHREAD_MUTEX_INITIALIZER;
static int kdrops_due;  /* kdrops is not empty: the keeper does them without a request */
static void kdrop_later(int slot)
{
    slock(&kdmu);
    (void)TRY_PUSH(kdrops, slot);
    __atomic_store_n(&kdrops_due, n_kdrops > 0, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&kdmu);
}

/* The keeper's listening socket's address (abstract, random), for the
 * socket handoff; kaddr_len 0: none. Set before KS_UP. */
static struct sockaddr_un kaddr;
static socklen_t kaddr_len;
static int kmode_p;  /* the keeper's pidfd_getfd works (else every handoff is over its socket) */

/* m, waiting at most ms on CLOCK_MONOTONIC (a step of the wall clock
 * neither shortens nor stretches it; pthread_mutex_clocklock needs glibc
 * 2.30, newer than the image builds against): 0, or ETIMEDOUT. */
static int lock_within(pthread_mutex_t *m, int ms)
{
    struct timespec t0, t;
    shim_image();
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        if (pthread_mutex_trylock(m) == 0) return 0;
        clock_gettime(CLOCK_MONOTONIC, &t);
        if ((t.tv_sec - t0.tv_sec) * 1000 + (t.tv_nsec - t0.tv_nsec) / 1000000 >= ms) return ETIMEDOUT;
        struct timespec nap = { 0, 200000 };
        nanosleep(&nap, NULL);
    }
}

/* request op on queue q; its res, or -2 when the keeper did not answer
 * within ms, kqmu included (the request is then withdrawn if not taken
 * yet; a drop withdrawn is left in kdrops for the keeper). *taken (may be
 * NULL): the keeper took the request (else it never will). */
static int kreq_t(int q, int op, int num, char kind, unsigned long long hid, int ms, int *taken)
{
    if (taken) *taken = 0;
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    ts.tv_sec += ms / 1000, ts.tv_nsec += (long)(ms % 1000) * 1000000L;
    if (ts.tv_nsec >= 1000000000L) ts.tv_sec++, ts.tv_nsec -= 1000000000L;
    if (lock_within(&kqmu, ms)) {  /* a keeper stopped holding it: no answer */
        if (op == KQ_DROP) kdrop_later(num);
        return -2;
    }
    struct kq *k = &kqs[q];
    unsigned long long seq = k->seq + 1;
    k->op = op, k->num = num, k->kind = kind, k->hid = hid, k->tid = ktid(), k->seq = seq, k->waiting = seq;
    pthread_cond_broadcast(&kq_work);
    while (k->done != seq && pthread_cond_timedwait(&kq_done, &kqmu, &ts) != ETIMEDOUT) {}
    int res = k->done == seq ? k->res : -2, later = 0;
    if (res == -2 && k->taken != seq) {
        k->op = 0;  /* withdrawn: the keeper takes it and does nothing */
        later = op == KQ_DROP;
    }
    if (taken) *taken = k->taken == seq;
    k->waiting = 0;  /* a handoff the keeper finishes now has no one to take its slot */
    pthread_mutex_unlock(&kqmu);
    /* after kqmu: out of memory, kdrop_later logs (mark_untracked) */
    if (later) kdrop_later(num);
    return res;
}
static int kreq(int q, int op, int num, char kind, unsigned long long hid, int ms)
{
    return kreq_t(q, op, num, kind, hid, ms, NULL);
}

/* A keeper's start, shared by its creator and the keeper (refs: the last
 * one frees it). st: 0 waiting, 1 ready, -1 failed (why), -2 given up by
 * the creator. probe: the fd the creator is about to hand over, a number
 * it holds (see keep_take). */
struct kstart {
    int probe, refs, st, kcmp, kerr, pmode;
    pid_t tid;
    unsigned long long start;
    struct sockaddr_un addr;
    socklen_t alen;
    char why[96];
    pthread_mutex_t m;
    pthread_cond_t cv;
};
static void kstart_unref(struct kstart *a)
{
    if (__atomic_sub_fetch(&a->refs, 1, __ATOMIC_SEQ_CST)) return;
    pthread_mutex_destroy(&a->m);
    pthread_cond_destroy(&a->cv);
    free(a);
}

/* Test hooks (the host tests define them before including this file):
 * nothing in a build of the library. STARTED: in a new keeper, after it
 * has its own table and a way to take fds, before it tells its creator.
 * DROP: after the keeper dropped its references, before it answers. TAKE:
 * in keep_take, between its copy and the kcmp check (num: the number). */
#ifndef GPUSHARE_KEEPER_TAKE_HOOK
#define GPUSHARE_KEEPER_TAKE_HOOK(num) do {} while (0)
#endif
#ifndef GPUSHARE_KEEPER_STARTED_HOOK
#define GPUSHARE_KEEPER_STARTED_HOOK() do {} while (0)
#endif
#ifndef GPUSHARE_KEEPER_DROP_HOOK
#define GPUSHARE_KEEPER_DROP_HOOK() do {} while (0)
#endif

/* In the keeper: g, its copy of the file at number num of the asker's
 * (tid's) table, checked with kcmp against num when kcmp works here
 * (another file there is refused), then recorded. The slot, or -1. */
static int keep_record(int g, int num, pid_t tid, char kind)
{
    GPUSHARE_KEEPER_TAKE_HOOK(num);
    if (__atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST) == 1 && syscall(SYS_kcmp, tid, ktid(), KCMP_FILE, num, g) != 0) {
        close(g);
        return -1;
    }
    slock(&klmu);
    int lost = TRY_PUSH(krefs, ((struct kref){ g, kind }));
    pthread_mutex_unlock(&klmu);
    if (lost) close(g);
    return lost ? -1 : g;
}

/* In the keeper: its own copy of the file at number num, taken with
 * pidfd_getfd (into this table; the app never sees its number). num is a
 * number the asker holds and has not handed to the app yet (an export's
 * fd before cuMemExportToShareableHandle returns, a verbs file before
 * ibv_open_device returns, or a restore's with the verbs gate closed): no
 * app code knows it, so only a thread closing a number it does not own
 * could change it. pidfd_getfd reads the thread-group leader's table: it
 * fails when that is gone (the main thread exited), when it is denied (a
 * seccomp profile without CAP_SYS_PTRACE) or when num is closed; then
 * KR_SOCKET: the asker hands it over the keeper's socket (keep_sock). */
static int keep_take(int pfd, int num, pid_t tid, char kind)
{
    int g = pfd < 0 ? -1 : (int)syscall(SYS_pidfd_getfd, pfd, num, 0);  /* O_CLOEXEC set by the kernel */
    if (g < 0) return KR_SOCKET;
    return keep_record(g, num, tid, kind);
}

/* In the keeper: one message from c, with exactly one fd (in *fd, else -1).
 * Every other fd that came with it is closed: an integer dropped does not
 * close its file. 0, or -1 (nothing, or not exactly one fd). */
static int keep_recv(int c, char *buf, size_t n, int *fd)
{
    union { struct cmsghdr h; char b[CMSG_SPACE(sizeof(int) * 16)]; } cb;
    struct iovec iov = { buf, n - 1 };
    struct msghdr m = { .msg_iov = &iov, .msg_iovlen = 1, .msg_control = cb.b, .msg_controllen = sizeof(cb.b) };
    *fd = -1;
    ssize_t r = recvmsg(c, &m, MSG_CMSG_CLOEXEC);
    if (r < 0) return -1;
    buf[r] = 0;  /* an empty message may still carry fds: closed below */
    int got = 0;
    for (struct cmsghdr *h = CMSG_FIRSTHDR(&m); h; h = CMSG_NXTHDR(&m, h)) {
        if (h->cmsg_level != SOL_SOCKET || h->cmsg_type != SCM_RIGHTS) continue;
        size_t k = (h->cmsg_len - CMSG_LEN(0)) / sizeof(int);
        for (size_t i = 0; i < k; i++) {
            int x;
            memcpy(&x, CMSG_DATA(h) + i * sizeof(int), sizeof(int));
            if (got++ == 0) *fd = x;
            else close(x);
        }
    }
    if (got != 1 || r == 0 || (m.msg_flags & MSG_CTRUNC)) {
        if (*fd >= 0) close(*fd);
        *fd = -1;
        return -1;
    }
    return 0;
}

/* In the keeper: close every connection queued on ls now, with what it
 * carried (a handoff given up before the keeper took it). Only while it
 * serves a request made under kmu: no asker has a connection queued then. */
static void keep_drain(int ls)
{
    for (int i = 0; ls >= 0 && i < 64; i++) {
        int c = accept4(ls, NULL, NULL, SOCK_CLOEXEC | SOCK_NONBLOCK);
        if (c < 0) return;
        char m[32];
        int fd = -1;
        keep_recv(c, m, sizeof(m), &fd);
        if (fd >= 0) close(fd);
        close(c);
    }
}

/* In the keeper: the connection the asker (tid) made to its listening
 * socket ls, with num over SCM_RIGHTS and "k <hid>". The asker's sender
 * has connected and sent before it asked, so its connection is queued
 * already: every queued connection is taken, none waited for. One from
 * another process (SO_PEERCRED) is closed unread; one of this process
 * whose message is not this handoff's generation (a sender too late for a
 * handoff given up) is closed with what it carried, and counted stale.
 * Bounded by 1 s even if connections keep coming. The slot, or -1 (ours
 * not among them). */
static int keep_accept(int ls, int num, pid_t tid, char kind, unsigned long long hid)
{
    struct timespec t0, t;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (;;) {
        clock_gettime(CLOCK_MONOTONIC, &t);
        if ((t.tv_sec - t0.tv_sec) * 1000 + (t.tv_nsec - t0.tv_nsec) / 1000000 >= 1000) return -1;
        int c = accept4(ls, NULL, NULL, SOCK_CLOEXEC | SOCK_NONBLOCK);
        if (c < 0) {
            if (errno == EINTR || errno == ECONNABORTED) continue;
            return -1;  /* the queue is empty (EAGAIN): ours is not there */
        }
        struct ucred u;
        socklen_t ul = sizeof(u);
        if (getsockopt(c, SOL_SOCKET, SO_PEERCRED, &u, &ul) || u.pid != getpid()) {
            close(c);  /* another process's: never read, never waited on */
            continue;
        }
        char m[32] = "";
        unsigned long long got = 0;
        int fd = -1;
        int rd = keep_recv(c, m, sizeof(m), &fd) == 0 && sscanf(m, "k %llu", &got) == 1;
        close(c);
        if (rd && got == hid && fd >= 0) return keep_record(fd, num, tid, kind);
        if (rd && got != hid) __atomic_add_fetch(&khand_stale, 1, __ATOMIC_SEQ_CST);
        if (fd >= 0) close(fd);
    }
}

/* An import's "whose" lookup with the keeper's copy of its fd (KQ_WHOSE,
 * see ucopy_whose). The keeper copies its reference in its own table and
 * starts a detached thread from itself, so the thread shares the keeper's
 * table and its blocked signals: the copy, the lookup's sockets and its
 * /proc reads are numbers there, never in the app's table. It writes no
 * log (fd 2 there is not the app's stderr). Its result is on the heap,
 * refs: the asker's, and one the keeper takes over when it takes the
 * request (the thread's, or dropped when it starts none; the asker drops
 * it for a request the keeper never took). kwhosers counts the threads
 * not done with their copy: keeper_health answers busy while one is (a
 * table other than the app's, which a checkpoint would miss, holds it). */
struct kwhose {
    int fd, refs, done, peer, mc, busy;
    unsigned long long key;
    pthread_mutex_t mu;
    pthread_cond_t cv;  /* CLOCK_MONOTONIC */
};
static int kwhosers;
static int find_exporter(const char *req, int fd, unsigned long long *key, int *mc, int *busy);
static void kwhose_unref(struct kwhose *w)
{
    if (__atomic_sub_fetch(&w->refs, 1, __ATOMIC_SEQ_CST)) return;
    pthread_mutex_destroy(&w->mu);
    pthread_cond_destroy(&w->cv);
    free(w);
}
static void *kwhose_main(void *arg)
{
    struct kwhose *w = arg;
    log_quiet = 1;
    unsigned long long key = 0;
    int mc = 0, busy = 0, peer = find_exporter("whose", w->fd, &key, &mc, &busy);
    close(w->fd);
    __atomic_sub_fetch(&kwhosers, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_lock(&w->mu);
    w->peer = peer, w->key = key, w->mc = mc, w->busy = busy, w->done = 1;
    pthread_cond_signal(&w->cv);
    pthread_mutex_unlock(&w->mu);
    kwhose_unref(w);
    return NULL;
}
/* In the keeper: w's lookup with a copy of reference slot (an import's,
 * kind 'u'), in a thread. 0, or -1 (no such reference, no copy, or no
 * thread). The keeper's reference to w is the thread's, or dropped. */
static int kwhose_start(struct kwhose *w, int slot)
{
    int d = -1;
    slock(&klmu);
    for (int i = 0; i < n_krefs; i++)
        if (krefs[i].slot == slot && krefs[i].kind == 'u') { d = fcntl(slot, F_DUPFD_CLOEXEC, 0); break; }
    pthread_mutex_unlock(&klmu);
    if (d < 0) {
        kwhose_unref(w);
        return -1;
    }
    w->fd = d;
    __atomic_add_fetch(&kwhosers, 1, __ATOMIC_SEQ_CST);
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    pthread_t t;
    int c = pthread_create(&t, &at, kwhose_main, w);
    pthread_attr_destroy(&at);
    if (!c) return 0;
    close(d);
    __atomic_sub_fetch(&kwhosers, 1, __ATOMIC_SEQ_CST);
    kwhose_unref(w);
    return -1;
}

/* The keeper: an empty fd table of its own; a pidfd of this process and a
 * listening socket there (each if it can); then requests from kqs until
 * KQ_EXIT. Every signal is blocked (set by its creator), so none meant for
 * the app lands here. It writes to no fd of the app's. */
static void *keeper_main(void *arg)
{
    struct kstart *a = arg;
    prctl(PR_SET_NAME, GPUSHARE_KEEPER_THREAD);
    char why[96] = "";
    int pfd = -1, ls = -1, kc = 1, ke = 0;
    struct sockaddr_un sa = { .sun_family = AF_UNIX };
    socklen_t sl = 0;
    if (keep_unshare()) snprintf(why, sizeof(why), "close_range and unshare(CLONE_FILES) refused: %s", strerror(errno));
    else {
        /* pidfd_getfd: the narrowest handoff (nothing in the app's table at
         * all). Where it is missing or denied, the socket. */
        pfd = (int)syscall(SYS_pidfd_open, getpid(), 0);
        int g = pfd < 0 ? -1 : (int)syscall(SYS_pidfd_getfd, pfd, a->probe, 0);
        if (g >= 0) close(g);
        else if (pfd >= 0) close(pfd), pfd = -1;
        unsigned long long r = 0;
        if (syscall(SYS_getrandom, &r, sizeof(r), 1 /* GRND_NONBLOCK */) != (long)sizeof(r)) {
            struct timespec ts;
            clock_gettime(CLOCK_MONOTONIC, &ts);
            r = (unsigned long long)ts.tv_nsec ^ ((unsigned long long)ts.tv_sec << 30) ^ (unsigned long long)ktid();
        }
        int n = snprintf(sa.sun_path + 1, sizeof(sa.sun_path) - 1, "nvsnap-gs-keep.%d.%016llx", (int)getpid(), r);
        sl = (socklen_t)(offsetof(struct sockaddr_un, sun_path) + 1 + n);
        ls = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (ls >= 0 && (bind(ls, (struct sockaddr *)&sa, sl) || listen(ls, 16))) close(ls), ls = -1;
        if (pfd < 0 && ls < 0) snprintf(why, sizeof(why), "neither pidfd_getfd nor a socket of its own");
        /* kcmp: works here, or denied (fd-identity-unverified). */
        int x = ls >= 0 ? ls : pfd;
        long k = x < 0 ? -1 : syscall(SYS_kcmp, ktid(), ktid(), KCMP_FILE, x, x);
        kc = k == 0 ? 1 : -1, ke = k == 0 ? 0 : errno;
    }
    unsigned long long start = why[0] ? 0 : task_start(ktid());  /* its identity, with the tid */
    if (!why[0] && !start) snprintf(why, sizeof(why), "its start time could not be read");
    GPUSHARE_KEEPER_STARTED_HOOK();
    pthread_mutex_lock(&a->m);
    int go = !why[0] && a->st == 0;
    if (a->st == 0) a->st = go ? 1 : -1;
    if (go) {
        a->tid = ktid(), a->start = start, a->kcmp = kc, a->kerr = ke, a->pmode = pfd >= 0;
        if (ls >= 0) a->addr = sa, a->alen = sl;
    } else snprintf(a->why, sizeof(a->why), "%s", why[0] ? why : "given up");
    pthread_cond_signal(&a->cv);
    pthread_mutex_unlock(&a->m);
    kstart_unref(a);
    /* Not go: given up, or no table or handoff of its own. Its table (if it
     * got one) goes with the thread. */
    if (!go) return NULL;
    for (;;) {
        slock(&kqmu);
        struct kq *k = NULL;
        for (;;) {  /* a request, or drops left without one (ucopy_drop) */
            for (int q = 0; !k && q < 2; q++) if (kqs[q].taken != kqs[q].seq) k = &kqs[q];
            if (k || __atomic_load_n(&kdrops_due, __ATOMIC_SEQ_CST)) break;
            pthread_cond_wait(&kq_work, &kqmu);
        }
        struct kq r = k ? *k : (struct kq){ 0 };
        if (k) k->taken = r.seq;
        pthread_mutex_unlock(&kqmu);
        slock(&kdmu);
        int *dr = kdrops, ndr = n_kdrops;
        kdrops = NULL, n_kdrops = cap_kdrops = 0;
        __atomic_store_n(&kdrops_due, 0, __ATOMIC_SEQ_CST);
        pthread_mutex_unlock(&kdmu);
        if (ndr) {  /* drops their askers gave up on */
            slock(&klmu);
            for (int j = 0; j < ndr; j++)
                for (int i = 0; i < n_krefs; i++)
                    if (krefs[i].slot == dr[j]) { close(krefs[i].slot); DEL(krefs, i); break; }
            pthread_mutex_unlock(&klmu);
        }
        free(dr);
        if (!k) continue;
        if (r.op == KQ_KEEP || r.op == KQ_DROP) keep_drain(ls);
        int res = -1;
        if (r.op == KQ_KEEP) res = keep_take(pfd, r.num, r.tid, r.kind);
        else if (r.op == KQ_KEEP_S) res = ls < 0 ? -1 : keep_accept(ls, r.num, r.tid, r.kind, r.hid);
        else if (r.op == KQ_DROP) {
            slock(&klmu);
            for (int i = 0; i < n_krefs; i++)
                if (krefs[i].slot == r.num) { close(krefs[i].slot); DEL(krefs, i); break; }
            pthread_mutex_unlock(&klmu);
            res = 0;
        } else if (r.op == KQ_WHOSE) res = kwhose_start((struct kwhose *)(uintptr_t)r.hid, r.num);
        else if (r.op == KQ_PING) res = 0;
        else if (r.op == KQ_EXIT) {
            kref_close_all();
            if (pfd >= 0) close(pfd);
            if (ls >= 0) close(ls);
            GPUSHARE_KEEPER_DROP_HOOK();
            res = 0;
        }
        slock(&kqmu);
        int gone = k->waiting != r.seq;  /* its asker gave up: no one will drop what it took */
        k->res = res, k->done = r.seq;
        pthread_cond_broadcast(&kq_done);
        pthread_mutex_unlock(&kqmu);
        if (gone && res >= 0 && (r.op == KQ_KEEP || r.op == KQ_KEEP_S)) {
            slock(&klmu);
            for (int i = 0; i < n_krefs; i++)
                if (krefs[i].slot == res) { close(krefs[i].slot); DEL(krefs, i); break; }
            pthread_mutex_unlock(&klmu);
        }
        if (r.op == KQ_EXIT) return NULL;
    }
}


/* A keeper, started if there is none (kmu held); probe: see struct
 * kstart. Its state after: KS_UP or KS_BROKEN. Without a thread, an fd
 * table of its own, or any way to take fds (pidfd_getfd, or a socket of
 * its own) it is never started: KS_BROKEN, and the app's copies of its
 * exports cannot be told (no reference is kept in the app's table
 * instead), so this process is not checkpointed. */
static int keeper_start(int probe)
{
    int st0 = kget();
    if (st0 != KS_NONE) return st0;
    pthread_once(&kq_once, kq_init);
    struct kstart *a = calloc(1, sizeof(*a));
    if (!a) {
        kset(KS_BROKEN, "no keeper (no memory for its start): the app's copies of its exports cannot be told");
        return KS_BROKEN;
    }
    a->probe = probe, a->refs = 2;
    pthread_mutex_init(&a->m, NULL);
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&a->cv, &ca);
    pthread_condattr_destroy(&ca);
    slock(&kqmu);  /* no request is left from a keeper "void" dropped */
    for (int q = 0; q < 2; q++) kqs[q].taken = kqs[q].done = kqs[q].seq;
    pthread_mutex_unlock(&kqmu);
    slock(&kdmu);  /* a dropped keeper's slots are not this one's */
    free(kdrops);
    kdrops = NULL, n_kdrops = cap_kdrops = 0;
    __atomic_store_n(&kdrops_due, 0, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&kdmu);
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);  /* inherited: the keeper never takes a signal */
    pthread_t t;
    int r = pthread_create(&t, NULL, keeper_main, a);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    int st = -1, kc = 0, ke = 0, pm = 0;
    pid_t tid = 0;
    unsigned long long tstart = 0;
    char why[128] = "";
    if (r) {
        a->refs = 1;
        snprintf(why, sizeof(why), "pthread_create: %s", strerror(r));
    } else {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_sec += 2;
        pthread_mutex_lock(&a->m);
        while (a->st == 0 && pthread_cond_timedwait(&a->cv, &a->m, &ts) != ETIMEDOUT) {}
        if (a->st == 0) a->st = -2;  /* given up: a late keeper sees it and exits, writing nothing */
        st = a->st;
        if (st == 1) {
            tid = a->tid, tstart = a->start, kc = a->kcmp, ke = a->kerr, pm = a->pmode;
            kaddr = a->addr, kaddr_len = a->alen;
        }
        snprintf(why, sizeof(why), "%s", st == -2 ? "it did not start in 2 s" : a->why);
        pthread_mutex_unlock(&a->m);
    }
    kstart_unref(a);
    if (st != 1) {
        if (!r) pthread_detach(t);
        char m[220];
        snprintf(m, sizeof(m), "no keeper (%s): the app's copies of its exports cannot be told", why);
        kset(KS_BROKEN, m);
        return KS_BROKEN;
    }
    keep_thr = t, keep_st = tstart, kmode_p = pm;
    kcmp_errno = ke;
    __atomic_store_n(&kcmp_state, kc, __ATOMIC_SEQ_CST);
    if (kc < 0) logf_("fd-identity-unverified: kcmp: %s: export copies are left at release and NCCL's verbs files "
                      "are told by number, as before", strerror(kcmp_errno));
    if (!pm) logf_("fd identity: no pidfd_getfd here: each fd is handed to the keeper over a socket made by a "
                   "short-lived thread with an fd table of its own");
    __atomic_add_fetch(&keep_gen, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&keep_tid, tid, __ATOMIC_SEQ_CST);
    kset(KS_UP, NULL);
    return KS_UP;
}

/* kmu: app threads wait; the control thread at most 2 s. */
static int kmu_lock(void)
{
    shim_image();
    if (!ctl_thread) return slock(&kmu);
    return lock_within(&kmu, 2000);
}

/* The socket handoff's sender: a detached thread with an fd table of its
 * own, a copy of the app's (ksend_unshare), so the socket it makes,
 * connects and sends over is never a number in the app's table, where an
 * app thread could put its own file (closing a number it does not own) and
 * get the export, or have its file closed. The keeper needs the same calls
 * for its own table: there is no keeper, and no handoff, without them.
 * Nothing before its answer blocks (no file is closed, the socket is
 * non-blocking). After it, it closes its copy of the app's table: a
 * file's flush may block there (FUSE, NFS), with no lock held and no one
 * waiting. Its request (struct ksend) is on the heap, shared with its
 * asker (refs), never on the asker's stack. ksenders counts the senders
 * not done closing; at KSEND_MAX a handoff is refused instead (none is
 * waited for), and handoffs work again once they finish. A sender frees
 * its count only once its copy is closed: one that cannot close it keeps
 * it (the copies may still be open, in a table a checkpoint would miss)
 * and marks the process not capturable (mark_handoff_refused). */
#define KSEND_MAX 4
static int ksenders;
static void mark_handoff_refused(const char *why);
struct ksend {
    int fd, res, done, refs, err;  /* err: res -6, the sender's errno */
    char m[32];
    pthread_mutex_t mu;
    pthread_cond_t cv;  /* CLOCK_MONOTONIC */
};
static void ksend_unref(struct ksend *k)
{
    if (__atomic_sub_fetch(&k->refs, 1, __ATOMIC_SEQ_CST)) return;
    pthread_mutex_destroy(&k->mu);
    pthread_cond_destroy(&k->cv);
    free(k);
}
/* Test hook (the host tests define it before including this file):
 * nothing in a build of the library. In a sender, after its answer,
 * before it closes its copy of the app's table. */
#ifndef GPUSHARE_KSEND_CLOSE_HOOK
#define GPUSHARE_KSEND_CLOSE_HOOK() do {} while (0)
#endif
static void *ksend_main(void *arg)
{
    struct ksend *k = arg;
    int res = -1, err = 0, own = ksend_unshare() == 0;
    if (!own) {
        res = -6, err = errno;  /* no copy of the table (no memory, or too many fds): this handoff's */
    } else if (fcntl(k->fd, F_GETFD) < 0) {
        res = -4;  /* the app closed fd: nothing to keep */
    } else {
        /* non-blocking: a full backlog (connections nobody else should
         * make) fails the send at once. A socket the copy has no room
         * for, or no memory, fails this handoff only (-6): the app's
         * table was full at that moment, not the keeper's. */
        int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (s < 0) res = -6, err = errno;
        else if (connect(s, (struct sockaddr *)&kaddr, kaddr_len) == 0) {
            if (msg_send(s, k->m, k->fd) == 0) res = 0;
            else if (errno == ENOMEM || errno == ENOBUFS || errno == EMFILE || errno == ENFILE || errno == ETOOMANYREFS)
                res = -6, err = errno;
        } else if (errno == EAGAIN)
            res = -3;  /* the backlog is full: connections of others, which the keeper closes */
        else if (errno == ENOMEM || errno == ENOBUFS)
            res = -6, err = errno;
        if (s >= 0) close(s);  /* what it sent stays queued for the keeper */
    }
    pthread_mutex_lock(&k->mu);
    k->res = res, k->err = err, k->done = 1;
    pthread_cond_signal(&k->cv);
    pthread_mutex_unlock(&k->mu);
    ksend_unref(k);
    GPUSHARE_KSEND_CLOSE_HOOK();
    /* not own: it is the app's table, nothing of it is closed */
    if (own && own_table_close()) {  /* the one refusal of the whole process: copies of the app's files stay */
        mark_handoff_refused("a handoff's sender could not close its copy of the fd table");
        return NULL;  /* its count stays */
    }
    __atomic_sub_fetch(&ksenders, 1, __ATOMIC_SEQ_CST);
    return NULL;
}

/* Why a handoff failed for its object only (struct exp, ucopy, rref:
 * uerr): an errno of its sender, or one of these. */
#define KU_BUSY (-1)  /* KSEND_MAX earlier senders still closing their copies */
#define KU_LATE (-2)  /* its sender did not answer within 2 s */
#define KU_GATED (-3) /* a verbs file opened with the gates closed: no sender started */
static void unkept_why(int e, char *b, size_t n)
{
    if (e == KU_BUSY) snprintf(b, n, "%d earlier handoffs' senders were still closing their copies of the fd table", KSEND_MAX);
    else if (e == KU_LATE) snprintf(b, n, "its sender did not answer within 2 s");
    else if (e == KU_GATED)
        snprintf(b, n, "opened after \"quiesce\" closed the gates, when a sender could be stopped by the freeze");
    else snprintf(b, n, "its sender: %s", strerror(e));
}

/* One sender for fd with message m: its answer within 2 s (the steps
 * before it do not block), or -5: this handoff failed, *ue says why
 * (unkept_why: KSEND_MAX senders still closing, no memory or thread for
 * one, no answer in time, or the sender's own failure in its copy of the
 * app's table). Nothing of the keeper's failed: it stays up. */
static int ksend_run(int fd, const char *m, int *ue)
{
    if (__atomic_add_fetch(&ksenders, 1, __ATOMIC_SEQ_CST) > KSEND_MAX) {
        __atomic_sub_fetch(&ksenders, 1, __ATOMIC_SEQ_CST);
        *ue = KU_BUSY;
        return -5;
    }
    struct ksend *k = calloc(1, sizeof(*k));
    if (!k) {
        __atomic_sub_fetch(&ksenders, 1, __ATOMIC_SEQ_CST);
        *ue = ENOMEM;
        return -5;
    }
    k->fd = fd, k->refs = 2;
    snprintf(k->m, sizeof(k->m), "%s", m);
    pthread_mutex_init(&k->mu, NULL);
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&k->cv, &ca);
    pthread_condattr_destroy(&ca);
    pthread_attr_t at;
    pthread_attr_init(&at);
    pthread_attr_setdetachstate(&at, PTHREAD_CREATE_DETACHED);
    sigset_t all, old;
    sigfillset(&all);
    pthread_sigmask(SIG_SETMASK, &all, &old);  /* inherited: no signal meant for the app lands on it */
    pthread_t t;
    int c = pthread_create(&t, &at, ksend_main, k);
    pthread_sigmask(SIG_SETMASK, &old, NULL);
    pthread_attr_destroy(&at);
    if (c) {
        __atomic_sub_fetch(&ksenders, 1, __ATOMIC_SEQ_CST);
        k->refs = 1;
        ksend_unref(k);
        *ue = c;
        return -5;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    ts.tv_sec += 2;
    pthread_mutex_lock(&k->mu);
    while (!k->done && pthread_cond_timedwait(&k->cv, &k->mu, &ts) != ETIMEDOUT) {}
    int res = k->done ? k->res : -5;
    if (res == -6) res = -5, *ue = k->err;
    else if (res == -5) *ue = KU_LATE;
    pthread_mutex_unlock(&k->mu);
    ksend_unref(k);  /* a late sender's send is closed by the keeper (keep_drain) */
    return res;
}

/* The socket handoff (kmu held): fd to the keeper's listening socket, sent
 * by a ksend thread. When other processes' connections fill the keeper's
 * backlog, the request is made anyway (the keeper closes them all, finds
 * nothing of ours) and the send is tried once more. The slot; -1; -2 (no
 * answer in 2 s); -4: fd is not open (the app closed it: nothing to keep);
 * or -5: this handoff failed (*ue; see ksend_run). */
static int keep_sock(int fd, char kind, int *ue)
{
    if (!kaddr_len) return -1;
    for (int tries = 0;; tries++) {
        unsigned long long hid = __atomic_add_fetch(&khand_gen, 1, __ATOMIC_SEQ_CST);
        char m[32];
        snprintf(m, sizeof(m), "k %llu", hid);
        int res = ksend_run(fd, m, ue);
        if (res == 0) return kreq(KQ_H, KQ_KEEP_S, fd, kind, hid, 2000);
        if (res != -3 || tries) return res == -3 ? -1 : res;
        if (kreq(KQ_H, KQ_KEEP_S, fd, kind, hid, 2000) == -2) return -2;  /* clears the backlog */
    }
}

/* A sender that could not close its copy of the app's table: copies of
 * the app's files stay in a table a checkpoint would miss, for good, so
 * this process is not checkpointed from then on (keeper_health refuses
 * "quiesce" and "void"). A handoff that fails (keep_sock -5) is not this:
 * only its object is unkept (struct exp, ucopy, rref: uerr), refused
 * while it lives. The keeper stays up and later handoffs go on. */
static int khand_refused;
static char khand_why[160];
static pthread_mutex_t khand_mu = PTHREAD_MUTEX_INITIALIZER;
static void mark_handoff_refused(const char *why)
{
    slock(&khand_mu);
    int first = !khand_refused;
    if (first) snprintf(khand_why, sizeof(khand_why), "%s", why);
    __atomic_store_n(&khand_refused, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&khand_mu);
    logf_("fd identity: %s: this process cannot be checkpointed; the keeper stays up", why);
}

/* Hand fd to the keeper: its slot there (gen: the keeper's); -1 (no
 * reference: the keeper failed, KS_BROKEN after; or an fd the app has
 * closed, which has nothing to keep); or -3: this handoff failed, *ue
 * says why (unkept_why), and only its object is unkept: the caller
 * records it so, and "quiesce" refuses while it lives. Nothing is kept in
 * the app's table instead. A failure of the keeper itself (its thread,
 * its table, its listening socket, an answer it did not give) is
 * KS_BROKEN; a sender's (EMFILE, ENFILE, ENOMEM, EAGAIN in its copy of
 * the app's table, or KSEND_MAX senders still closing) is the object's. Each
 * request to the keeper waits at most 2 s, kqmu included (kreq), and each
 * sender's answer 2 s: 12 s in the worst case, a pidfd_getfd that failed
 * then a socket handoff that met a full backlog and sent again; after kmu,
 * which the control thread waits at most 2 s for. An app thread is here
 * only through an entry point, which is not cancellable (NOCANCEL). */
static int keep_fd(int fd, char kind, unsigned *gen, int *ue)
{
    int slot = -1;
    *gen = 0, *ue = 0;
    if (fd < 0) return -1;
    if (kmu_lock()) return -1;
    if (keeper_start(fd) == KS_UP) {
        slot = kmode_p ? kreq(KQ_H, KQ_KEEP, fd, kind, 0, 2000) : KR_SOCKET;
        /* A verbs file NCCL opens with the gates closed (no device open at
         * "quiesce", so no fence held its open): its caller is inside the
         * verbs gate, which "quiesce" waits for after the memory gate, so it
         * cannot wait in the memory gate as exports and imports do. No
         * sender is started (one could still be closing when the tool
         * freezes the app, and the armed "void" would wait on it): the
         * file is unkept, and "release" and every "quiesce" refuse while it
         * lives. The control thread's own (a restore's) are handed over. */
        if (slot == KR_SOCKET && kind == 'r' && !ctl_thread && __atomic_load_n(&mgate.closed, __ATOMIC_SEQ_CST))
            slot = -5, *ue = KU_GATED;
        else if (slot == KR_SOCKET) slot = keep_sock(fd, kind, ue);
        *gen = __atomic_load_n(&keep_gen, __ATOMIC_SEQ_CST);
        if (slot == -5) {
            char w[120];
            unkept_why(*ue, w, sizeof(w));
            logf_("fd identity: a handoff to the keeper failed (%s): that %s is unkept, and \"quiesce\" refuses while "
                  "it lives; the keeper stays up", w, kind == 'e' ? "export" : kind == 'u' ? "import" : "verbs file");
            slot = -3;
        } else if (slot < 0 && slot != -4)
            kset(KS_BROKEN, slot == -2 ? "the keeper did not take a reference within 2 s"
                                       : "the keeper could not take a reference");
        if (slot < 0 && slot != -3) slot = -1;
    }
    pthread_mutex_unlock(&kmu);
    return slot;
}

/* The keeper closes slot (of keeper gen), if that keeper is still there. */
static void keep_drop(int slot, unsigned gen)
{
    if (slot < 0) return;
    if (kmu_lock()) return;
    if (__atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST) && gen == __atomic_load_n(&keep_gen, __ATOMIC_SEQ_CST) &&
        kreq(KQ_H, KQ_DROP, slot, 0, 0, 2000) == -2)
        kset(KS_BROKEN, "the keeper did not drop a reference within 2 s");
    pthread_mutex_unlock(&kmu);
}

/* Is fd (in this process's table) the file at slot (keeper gen)? 1 yes,
 * 0 no (also: no such reference, or kcmp denied at the keeper's start),
 * -1 unproven (kcmp worked there and errs now). */
static int kref_same(int fd, int slot, unsigned gen)
{
    shim_image();
    pid_t kt = __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST);
    if (slot < 0 || !kt || gen != __atomic_load_n(&keep_gen, __ATOMIC_SEQ_CST)) return 0;
    long r = syscall(SYS_kcmp, ktid(), kt, KCMP_FILE, fd, slot);
    if (r == 0) return 1;
    if (r > 0) return 0;
    return __atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST) == 1 ? -1 : 0;
}

/* NCCL's verbs files, handed over as libnvsnap_ibv opens them (rmu). */
struct rref { int fd, slot; unsigned gen; int uerr; /* as in struct exp */ };
VEC(struct rref, rrefs);
static pthread_mutex_t rmu = PTHREAD_MUTEX_INITIALIZER;

/* libnvsnap_ibv: fd is a verbs file of a context it opened (open 1), or
 * is about to close (0). */
__attribute__((visibility("default"))) void nvsnap_gpushare_rdma_fd(int fd, int open)
{
    NOCANCEL;
    if (fd < 0) return;
    shim_image();
    unsigned gen = 0;
    int ue = 0, slot = open ? keep_fd(fd, 'r', &gen, &ue) : -1, old = -1;
    unsigned ogen = 0;
    slock(&rmu);
    for (int i = 0; i < n_rrefs; i++)
        if (rrefs[i].fd == fd) { old = rrefs[i].slot, ogen = rrefs[i].gen; DEL(rrefs, i); break; }
    int lost = open && TRY_PUSH(rrefs, ((struct rref){ fd, slot < 0 ? -1 : slot, gen, slot == -3 ? ue : 0 }));
    pthread_mutex_unlock(&rmu);
    if (lost) keep_drop(slot, gen);
    keep_drop(old, ogen);
}

/* Is NCCL's number fd still the file handed over when it opened? With no
 * keeper, or kcmp denied at its start: yes (told by number, as before). */
static int rref_ok(int fd)
{
    shim_image();
    if (!__atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST) || __atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST) != 1) return 1;
    int slot = -1;
    unsigned gen = 0;
    slock(&rmu);
    for (int i = 0; i < n_rrefs; i++) if (rrefs[i].fd == fd) slot = rrefs[i].slot, gen = rrefs[i].gen;
    pthread_mutex_unlock(&rmu);
    return kref_same(fd, slot, gen) == 1;
}

/* Is fd export i? 1, 0, or -1 (unproven): see kref_same. */
static int exp_same(int i, int fd)
{
    return kref_same(fd, exps[i].slot, exps[i].gen);
}

/* ── An import's fd, held by the keeper (invariant 9) ──────────────── *
 * An import whose exporter was not found when it was made is looked up
 * again at "quiesce" (struct imp), with its fd. The shim holds no fd in
 * the app's table: a number there the app can close and reuse (a double
 * close, a close_range) between any check of it and its close, so the
 * shim would close or send the app's file. The fd is held by the keeper
 * in its own table (kind 'u'), taken during the app's import call (as
 * exports are, with the same handoffs: keep_fd); the lookup ("whose")
 * sends a copy the keeper makes in that table (KQ_WHOSE); a drop is the
 * keeper's (kdrops). Nothing is closed by number in the app's table, and
 * kcmp being denied changes nothing here. With no keeper (KS_BROKEN, a
 * refused handoff, a fork child of the parent's), nothing is kept: the
 * import has no known exporter, and "quiesce" refuses it. */

/* Test hook (the host tests define it before including this file):
 * nothing in a build of the library. In ucopy_drop, before the drop. */
#ifndef GPUSHARE_IMPORT_DROP_HOOK
#define GPUSHARE_IMPORT_DROP_HOOK() do {} while (0)
#endif

/* Have the keeper take fd (the app's number, during its import call)
 * into u. Before mu: keep_fd takes kmu. */
static void ucopy_keep(int fd, struct ucopy *u)
{
    int ue = 0;
    u->slot = keep_fd(fd, 'u', &u->gen, &ue);
    u->kept = u->slot >= 0;
    u->uerr = u->slot == -3 ? ue : 0;  /* its handoff failed: refused while it lives (shared_refusal) */
}

/* The keeper drops u, if that keeper is still there. Without kmu
 * (callers may hold mu, which comes after it): left in kdrops, and the
 * keeper woken; a kqmu held past 100 ms (by a frozen app thread) leaves
 * the drop to its next request. */
static void ucopy_drop(struct ucopy *u)
{
    if (!u->kept) return;
    shim_image();
    GPUSHARE_IMPORT_DROP_HOOK();
    if (__atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST) && u->gen == __atomic_load_n(&keep_gen, __ATOMIC_SEQ_CST)) {
        kdrop_later(u->slot);
        if (!lock_within(&kqmu, 100)) {
            pthread_cond_broadcast(&kq_work);
            pthread_mutex_unlock(&kqmu);
        }
    }
    u->kept = 0, u->slot = -1;
}

/* Which process on this node exported u's fd (the control thread, mu
 * held: on the control queue, as mu comes after kmu): its pid, or 0. The
 * keeper's lookup thread (kwhose_main) asks; waited for 2 min at most.
 * *busy (may be NULL): a process could not say, or there was no answer. */
#define KWHOSE_MS 120000
static int ucopy_whose(struct ucopy *u, unsigned long long *key, int *mc, int *busy)
{
    shim_image();
    if (busy) *busy = 0;
    if (!u->kept || !__atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST) ||
        u->gen != __atomic_load_n(&keep_gen, __ATOMIC_SEQ_CST))
        return 0;
    struct kwhose *w = calloc(1, sizeof(*w));
    if (!w) {
        if (busy) *busy = 1;
        return 0;
    }
    w->refs = 2, w->fd = -1;
    pthread_mutex_init(&w->mu, NULL);
    pthread_condattr_t ca;
    pthread_condattr_init(&ca);
    pthread_condattr_setclock(&ca, CLOCK_MONOTONIC);
    pthread_cond_init(&w->cv, &ca);
    pthread_condattr_destroy(&ca);
    int taken = 0, r = kreq_t(KQ_C, KQ_WHOSE, u->slot, 'u', (unsigned long long)(uintptr_t)w, 2000, &taken);
    if (!taken) kwhose_unref(w);  /* the keeper's: it never had it */
    int peer = 0, done = 0, b = r != -1;  /* -1: the keeper has no such reference */
    if (r == 0) {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        ts.tv_sec += KWHOSE_MS / 1000;
        pthread_mutex_lock(&w->mu);
        while (!w->done && pthread_cond_timedwait(&w->cv, &w->mu, &ts) != ETIMEDOUT) {}
        if ((done = w->done)) {
            peer = w->peer, b = w->busy;
            if (peer) *key = w->key, *mc = w->mc;
        }
        pthread_mutex_unlock(&w->mu);
    }
    kwhose_unref(w);
    if (busy) *busy = !peer && b;
    return peer;
}

/* How long "quiesce" and "void" wait for handoff senders and import
 * lookups still holding a copy of the app's fds (keeper_health): a
 * sender's wait is its close of a copy of the app's fd table, which grows
 * with the app's fd count (KEEPER_SETTLE_MS covers 20000 fds many times
 * over: tests/gpushare/host/test_import_keeper.py, qbusy), or a flush
 * that blocks (FUSE, NFS). After it, the answer is "err busy (keeper:
 * ...)", which the tool retries until its deadline. */
#define KEEPER_SETTLE_MS 2000
static void keeper_settle(void)
{
    for (int i = 0; i < KEEPER_SETTLE_MS && (__atomic_load_n(&ksenders, __ATOMIC_SEQ_CST) ||
                                             __atomic_load_n(&kwhosers, __ATOMIC_SEQ_CST)); i++)
        usleep(1000);
}

static int keeper_lookup_health(char *why, size_t n)
{
    int nw = __atomic_load_n(&kwhosers, __ATOMIC_SEQ_CST);
    if (!nw) return 0;
    snprintf(why, n, "%d import lookups still hold a copy of an import's fd", nw);
    return -2;
}

/* Before anything is released (control thread): 0 if the keeper's state
 * lets the app's copies of its exports be told: KS_NONE, or KS_UP with
 * the keeper the thread it was (tid and start time) and a "ping" answered
 * within 500 ms. Else -1 with why (an UP keeper that fails is KS_BROKEN
 * after), or -2 with why: busy, senders or lookups still hold copies
 * (transient: the caller answers "err busy", which the tool retries). */
static int keeper_health(char *why, size_t n)
{
    shim_image();
    keeper_settle();
    if (__atomic_load_n(&khand_refused, __ATOMIC_SEQ_CST)) {
        slock(&khand_mu);
        snprintf(why, n, "handoff refused (%.70s)", khand_why);
        pthread_mutex_unlock(&khand_mu);
        return -1;
    }
    /* A sender still closing its copy of the app's table holds the app's
     * files there, exports included, in a table of its own that a
     * checkpoint would miss: busy until it is done (waited for
     * KEEPER_SETTLE_MS above). */
    int ns = __atomic_load_n(&ksenders, __ATOMIC_SEQ_CST);
    if (ns > 0) {
        snprintf(why, n, "%d handoff senders still closing their copies of the fd table", ns);
        return -2;
    }
    /* The same for a lookup thread's copy of an import's fd (kwhose_main). */
    if (keeper_lookup_health(why, n)) return -2;
    int k = kget();
    if (k == KS_BROKEN) { snprintf(why, n, "broken (see the log)"); return -1; }
    if (k != KS_UP) return 0;
    const char *bad = NULL;
    if (!keeper_is_it()) bad = "the keeper thread is gone";
    else if (kreq(KQ_C, KQ_PING, 0, 0, 0, 500) != 0) bad = "no pong within 500 ms";
    /* A KQ_WHOSE taken before its caller timed out may have started
     * its lookup after the first check. The keeper processes that
     * request before the ping, so its copy is now accounted for. */
    if (!bad) return keeper_lookup_health(why, n);
    kset(KS_BROKEN, bad);
    snprintf(why, n, "unhealthy (%s)", bad);
    return -1;
}

/* A fork child has no keeper: the parent's slots are not its references
 * (shim_reset: locks there). */
static void keep_reset(void)
{
    __atomic_store_n(&keep_tid, 0, __ATOMIC_SEQ_CST);
    keep_st = 0;
    kcmp_state = 0;
    void_armed = 0;
    memset(kqs, 0, sizeof(kqs));
    kaddr_len = 0, kmode_p = 0;
    ksenders = 0;  /* the parent's senders are not threads here */
    kwhosers = 0;  /* nor its lookups */
    khand_refused = 0;  /* the parent's refused handoff left a reference missing there, not here */
    khand_why[0] = 0;
    kdrops_due = 0;
    kstate = KS_NONE;
}

/* Each entry of directory path (getdents64: no malloc, as threads that
 * may hold the allocator's lock are frozen): fn(name, arg); 0, or -1. */
static int each_entry(const char *path, void (*fn)(const char *, int, void *), void *arg)
{
    int d = open(path, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (d < 0) return -1;
    char buf[4096];
    long n;
    while ((n = syscall(SYS_getdents64, d, buf, sizeof(buf))) > 0)
        for (long o = 0; o < n;) {
            struct ld64 *e = (struct ld64 *)(buf + o);
            o += e->reclen;
            if (e->name[0] != '.') fn(e->name, d, arg);
        }
    /* rdma_task_one distinguishes a vanished task from a failed scan. */
    int err = errno;
    close(d);
    if (n < 0) errno = err;
    return n < 0 ? -1 : 0;
}

/* Every thread of this process but this one (the control thread), the
 * keeper, a running sync and the driver's restore thread is stopped by the
 * tool's ptrace freeze ('t'). Told by tid, never by name: an app thread
 * may take the library's names. A thread whose state cannot be read is
 * neither stopped nor gone: unproven (st '?'), so "void" refuses. Only
 * ENOENT or ESRCH say it exited. */
struct frz { int rtid, bad, tid; char st; };
static void frozen_one(const char *name, int dirfd, void *arg)
{
    struct frz *f = arg;
    int tid = atoi(name);
    if (f->bad || tid <= 0 || tid == (int)ktid() || tid == __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST) ||
        tid == __atomic_load_n(&sync_tid, __ATOMIC_SEQ_CST) || tid == f->rtid)
        return;
    char p[48], b[512];
    snprintf(p, sizeof(p), "%s/stat", name);
    int fd = openat(dirfd, p, O_RDONLY | O_CLOEXEC);
    ssize_t k = fd < 0 ? -1 : read(fd, b, sizeof(b) - 1);
    int e = errno;
    if (fd >= 0) close(fd);
    if (k < 0 && (e == ENOENT || e == ESRCH)) return;  /* exited */
    char *c = NULL;
    if (k > 0) {
        b[k] = 0;
        c = strrchr(b, ')');
    }
    if (!c || c[1] != ' ' || !c[2]) { f->bad = 1, f->tid = tid, f->st = '?'; return; }
    if (c[2] != 't') f->bad = 1, f->tid = tid, f->st = c[2];
}

/* "tids": the library's own threads, which the tool's freeze leaves
 * running, each as role:tid:start time (/proc stat field 22): c, the
 * control thread; k, the keeper; s, a running sync. The tool tells them by
 * tid and start time, never by name. */
static void do_tids(char *reply, size_t n)
{
    pid_t t[3] = { ktid(), __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST), __atomic_load_n(&sync_tid, __ATOMIC_SEQ_CST) };
    const char role[3] = { 'c', 'k', 's' };
    int k = snprintf(reply, n, "ok tids");
    for (int i = 0; i < 3 && k > 0 && (size_t)k < n; i++) {
        if (!t[i]) continue;
        errno = 0;
        unsigned long long st = task_start(t[i]);
        /* Left out only when it is gone (it cannot run). Any other failure
         * (no free fd: EMFILE) is an error: a list without one of them
         * would have the tool freeze it, the control thread included. */
        if (!st && errno != ENOENT && errno != ESRCH) {
            snprintf(reply, n, "err tids (the start time of thread %c:%d could not be read: %s): none can be named, "
                     "so nothing may be frozen", role[i], (int)t[i], errno ? strerror(errno) : "unparsed");
            return;
        }
        if (st) k += snprintf(reply + k, n - k, " %c:%d:%llu", role[i], (int)t[i], st);
    }
}

/* The app's copies of its exports, pointed at /dev/null. */
struct vd { int nul, nv, unproven; pid_t kt; };
static void void_one(const char *name, int dirfd, void *arg)
{
    struct vd *v = arg;
    int fd = atoi(name), fl;
    (void)dirfd;
    if (v->unproven || fd == v->nul) return;
    int same = 0;
    for (int i = 0; !same && i < n_krefs; i++) {
        if (krefs[i].kind != 'e') continue;
        long r = syscall(SYS_kcmp, ktid(), v->kt, KCMP_FILE, fd, krefs[i].slot);
        if (r < 0 && errno != EBADF) { v->unproven = 1; return; }  /* EBADF: fd closed meanwhile */
        same = r == 0;
    }
    if (!same) return;
    if ((fl = fcntl(fd, F_GETFD)) >= 0 && dup3(v->nul, fd, fl & FD_CLOEXEC ? O_CLOEXEC : 0) >= 0) v->nv++;
    else v->unproven = 2;
}

/* "void [restore tid]", sent by the tool after a full or partial "release",
 * with the app's threads frozen: the app's copies of its exported fds
 * pinned the memory "release" freed, and CRIU cannot dump them. Then the
 * keeper drops every reference and exits. Takes neither mu nor kmu: a
 * frozen app thread may hold them. */
static void refuse_unkept(char *reply, size_t n);
static int rdma_fence_frozen(char *reply, size_t n);
static void do_void(char *reply, size_t n, const char *arg)
{
    /* void_all freezes every rank, even one whose release refused before
     * dropping anything. Its frozen threads may hold mu or rmu.
     * Leave the unfrozen preflight ("void 0") and every armed void intact. */
    const char *mode = arg ? strchr(arg, ' ') : NULL;
    if (mode && !strcmp(mode, " rollback") && !__atomic_load_n(&void_armed, __ATOMIC_SEQ_CST)) {
        snprintf(reply, n, "ok not released");
        return;
    }
    char why[96];
    /* Unarmed ("void 0", before the vote and the release): the probe that
     * the keeper is fit to be relied on; armed, its state may not have
     * changed since (a handoff that failed meanwhile). */
    int kh = keeper_health(why, sizeof(why));
    if (kh) {
        snprintf(reply, n, kh == -2 ? "err busy (keeper: %s)" : "err keeper %s: the app's copies of its exports cannot be told",
                 why);
        return;
    }
    if (!__atomic_load_n(&void_armed, __ATOMIC_SEQ_CST)) {
        /* Unarmed: the app is not frozen, so the state lock can be waited
         * for (2 s); an unkept object refuses as at "quiesce". (Armed,
         * "release" has refused one already, and nothing is exported,
         * imported or opened since: the gates are closed.) */
        if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
        reply[0] = 0;
        refuse_unkept(reply, n);
        pthread_mutex_unlock(&mu);
        if (!reply[0]) snprintf(reply, n, "ok not released");
        return;
    }
    struct frz f = { arg ? atoi(arg) : 0, 0, 0, 0 };
    if (each_entry("/proc/self/task", frozen_one, &f) || f.bad) {
        snprintf(reply, n, f.bad ? "err not frozen (thread %d is in state %c)" : "err not frozen (threads unreadable)",
                 f.tid, f.st);
        return;
    }
    pid_t kt = __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST);
    int state = __atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST);
    struct vd v = { open("/dev/null", O_RDWR | O_CLOEXEC), 0, 0, kt };
    if (v.nul < 0) { snprintf(reply, n, "err /dev/null: %s", strerror(errno)); return; }
    /* kcmp denied at the keeper's start: nothing is compared with its
     * references (none voided, as before). No handoff runs while the fd
     * table is walked: exports come through the memory gate, closed since
     * "quiesce", and the threads that open or close verbs files are frozen;
     * klmu keeps krefs whole against the keeper's own "d" (a drop the app
     * asked for before the freeze, answered late). */
    slock(&klmu);
    int saved = n_krefs;
    if (!kt || state != 1) n_krefs = 0;
    int r = each_entry("/proc/thread-self/fd", void_one, &v);
    n_krefs = saved;
    pthread_mutex_unlock(&klmu);
    close(v.nul);
    if (r || v.unproven) {
        snprintf(reply, n, "err fd-identity-unproven (%s): the app's copies of its exports cannot be told",
                 r ? "its fd table could not be read" : v.unproven == 2 ? "one could not be pointed at /dev/null"
                 : "kcmp failed after it worked");
        return;
    }
    if (kt) {
        int ok = kreq(KQ_C, KQ_EXIT, 0, 0, 0, 2000) == 0;
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 2;
        if (!ok || pthread_timedjoin_np(keep_thr, NULL, &ts)) {
            kset(KS_BROKEN, "it did not drop its references and exit within 2 s");
            snprintf(reply, n, "err keeper (it did not drop its references and exit within 2 s)");
            return;
        }
        __atomic_store_n(&keep_tid, 0, __ATOMIC_SEQ_CST);
        __atomic_store_n(&kcmp_state, 0, __ATOMIC_SEQ_CST);
    }
    /* Last, frozen: no RDMA file or mapping may be left for the dump (R2).
     * What "void" is for is done (the copies voided, the keeper gone), so
     * it disarms either way; RDMA left answers "err rdma-left: ...", on
     * which the tool rolls the capture back (load, remap, resume), as after
     * a failed release, instead of checkpointing. */
    int left = rdma_fence_frozen(reply, n);
    __atomic_store_n(&void_armed, 0, __ATOMIC_SEQ_CST);
    kset(KS_NONE, kt ? "dropped by \"void\"" : NULL);
    if (left) return;
    int k = snprintf(reply, n, "ok %d fd(s) the app kept of its exports pointed at /dev/null", v.nv);
    if (kt && state == -1 && k > 0 && (size_t)k < n)
        snprintf(reply + k, n - k, "; fd-identity-unverified (kcmp: %s): none voided, as before", strerror(kcmp_errno));
}

static void gate_enter(struct gate *g)
{
    /* A child made without the atfork handlers resets its state (the
     * gates' counts too) at its first use of the shim: before this count,
     * so the gate_exit that follows does not take it below 0. */
    shim_image();
    if (ctl_thread) {  /* counted, so gate_exit stays paired */
        __atomic_add_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
        return;
    }
    for (;;) {
        __atomic_add_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&g->closed, __ATOMIC_SEQ_CST)) return;
        __atomic_sub_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
        /* An app thread waits here only through an entry point, which is
         * not cancellable (NOCANCEL): cancelled in the wait it would leave
         * with gate_mu held and counted as waiting. */
        slock(&gate_mu);
        g->waiting++;
        while (g->closed && !g->pass) pthread_cond_wait(&gate_cv, &gate_mu);
        g->waiting--;
        int passed = g->closed;
        if (passed) {  /* let through by "step" */
            g->pass--;
            __atomic_add_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
        }
        pthread_mutex_unlock(&gate_mu);
        if (passed) return;
    }
}

static void gate_exit(struct gate *g)
{
    /* A launch that ran with the gate closed (let through, or already past
     * it when it closed): a sync must start after it to cover it. */
    if (__atomic_load_n(&g->closed, __ATOMIC_SEQ_CST)) __atomic_add_fetch(&launch_gen, 1, __ATOMIC_SEQ_CST);
    __atomic_sub_fetch(&g->inflight, 1, __ATOMIC_SEQ_CST);
}

/* Close the gate and wait for calls already past it. */
static int gate_close(struct gate *g, int ms)
{
    __atomic_store_n(&g->closed, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < ms && __atomic_load_n(&g->inflight, __ATOMIC_SEQ_CST); i++) usleep(1000);
    return __atomic_load_n(&g->inflight, __ATOMIC_SEQ_CST) ? -1 : 0;
}

static void ibv_unfence(void);

/* Set for good by a "release" that NCCL's verbs refused after the fence
 * (libnvsnap_ibv's nvsnap_ibv_doomed): every rank fenced, so the others
 * may be destroying their queue pairs, and this one's are not re-created
 * by a rollback (it released nothing). The process must not run again:
 * its gates stay closed, and every command that would let it run answers
 * DOOMED_REPLY (the tool's rollback fails, and the workload is replaced). */
static int ibv_doomed_here;
/* The last "quiesce" fenced NCCL's verbs, and nothing has let them run
 * since (ibv_unfence) or released them. A "release" that then cannot even
 * take the state lock leaves this process as one that refused its release
 * after the fence (do_release). Only the control thread touches both. */
static int ibv_fenced_here;
#define DOOMED_REPLY "err this process refused its RDMA release after its peers were fenced; " \
                     "it cannot run again (replace it)"

/* mu held: 1 (reply set, mu released) once a release was refused so. */
static int refuse_doomed(char *reply, size_t n)
{
    if (!ibv_doomed_here) return 0;
    snprintf(reply, n, DOOMED_REPLY);
    pthread_mutex_unlock(&mu);
    return 1;
}

/* Open both gates, and NCCL's verbs if a "quiesce" left them held. Never
 * after a refused release (ibv_doomed_here). */
static void gate_open(void)
{
    if (ibv_doomed_here) return;
    slock(&gate_mu);
    lgate.closed = mgate.closed = 0;
    lgate.pass = mgate.pass = 0;
    __atomic_add_fetch(&launch_gen, 1, __ATOMIC_SEQ_CST);  /* syncs running now miss what launches next */
    pthread_cond_broadcast(&gate_cv);
    pthread_mutex_unlock(&gate_mu);
    ibv_unfence();
    nvsnap_ucx_open();  /* UCX work held by a quiesce that went no further */
}

static int held;  /* "resume hold" left the gates closed for "open" */

/* ── Control commands ─────────────────────────────────────────────────── */

/* Is the import still in use by the app (mu held)? NCCL imports its own
 * fabric export to probe IMEX, then drops it. A handle the app retained
 * at one of its mappings keeps it too, unmapped or not (rtn_held). */
static int imp_live(int i)
{
    if (!imps[i].app_released || rtn_held(imps[i].cur_h) || imp_pending(i)) return 1;
    for (int j = 0; j < n_maps; j++) if (maps[j].imp == i) return 1;
    return 0;
}

static int find_exporter(const char *req, int fd, unsigned long long *key, int *mc, int *busy);

/* Is import i mapped, and only by CUDA IPC opens (mu held)? */
static int imp_ipc_only(int i)
{
    int n = 0;
    for (int j = 0; j < n_maps; j++)
        if (maps[j].imp == i) { if (!maps[j].ipc) return 0; n++; }
    return n > 0;
}

/* The dead allocation: one granule per device, mapped over every granule
 * of a stale CUDA IPC mapping (struct imp, dead_ipc) at "remap". Reads
 * there return what it holds and writes land in it: CUDA leaves the
 * range undefined once its exporter frees the memory. Released at
 * "release", once nothing maps it; created again at "remap". */
static CUmemGenericAllocationHandle dead_h[MAX_DEV];
static size_t dead_gran[MAX_DEV];

/* Unmap the dead allocation's granules over m (mu held). All or
 * nothing: a granule that will not unmap stops it, and those unmapped
 * before it are mapped back, so m is either all unmapped (CUDA_SUCCESS)
 * or as it was. If one cannot be mapped back, m is marked down: its
 * "remap" then maps the range again over a granule still mapped, which
 * the driver refuses, and the restore or rollback fails (cold start). */
static CUresult dead_unmap(struct map *m)
{
    size_t g = m->dead, ng = m->size / g, o = 0;
    CUresult r = CUDA_SUCCESS;
    if (m->gone) {  /* broken by an earlier failure: unmap only what is left */
        for (size_t k = 0; k < ng; k++) {
            if (m->gone[k]) continue;
            if ((r = REAL(r_unmap, "cuMemUnmap")(m->va + k * g, g)) != CUDA_SUCCESS) return r;
            m->gone[k] = 1;
        }
        free(m->gone);
        m->gone = NULL;
        return CUDA_SUCCESS;
    }
    /* The granule map a failure below needs, reserved before any granule
     * changes: out of memory, nothing is unmapped (never abort()). */
    unsigned char *spare = calloc(ng, 1);
    if (!spare) {
        logf_("stale CUDA IPC mapping %#llx+%zu: out of memory: not unmapped", (unsigned long long)m->va, m->size);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (; o < m->size; o += g)
        if ((r = REAL(r_unmap, "cuMemUnmap")(m->va + o, g)) != CUDA_SUCCESS) break;
    if (r == CUDA_SUCCESS) {
        free(spare);
        return r;
    }
    for (size_t b = 0; b < o; b += g) {
        int mapped = REAL(r_map, "cuMemMap")(m->va + b, g, 0, dead_h[m->dead_dev], 0) == CUDA_SUCCESS;
        if (mapped && REAL(r_set_access, "cuMemSetAccess")(m->va + b, g, m->acc, m->nacc) == CUDA_SUCCESS) continue;
        logf_("stale CUDA IPC mapping %#llx+%zu: granule %#llx neither unmaps nor maps back", (unsigned long long)m->va,
              m->size, (unsigned long long)(m->va + b));
        /* (b, o) is unmapped. Granule b is gone only if it is unmapped:
         * its map failed, or it unmaps now after its access failed. One
         * still mapped stays recorded, so close and "release" unmap it
         * (a reservation with a mapping in it cannot be freed). */
        int b_gone = !mapped || REAL(r_unmap, "cuMemUnmap")(m->va + b, g) == CUDA_SUCCESS;
        m->gone = spare, spare = NULL;
        for (size_t k = b / g + !b_gone; k < o / g; k++) m->gone[k] = 1;
        m->down = 1;
        break;
    }
    free(spare);
    return r;
}

/* Map the dead allocation over all of m (mu held), with m's access. All
 * or nothing: on any failure nothing of it stays mapped there, m stays
 * down, and the reply says why ("remap" fails: invariant 11). A range
 * that is not whole granules is refused. */
static CUresult dead_map(struct map *m, char *reply, size_t n)
{
    int dev = m->nacc > 0 && m->acc[0].location.type == CU_MEM_LOCATION_TYPE_DEVICE ? m->acc[0].location.id : -1;
    if (m->gone) {
        snprintf(reply, n, "err remap stale CUDA IPC mapping %#llx+%zu: a granule of it could neither be unmapped "
                 "nor mapped back", (unsigned long long)m->va, m->size);
        return CUDA_ERROR_INVALID_VALUE;
    }
    if (dev < 0 || dev >= MAX_DEV) {
        snprintf(reply, n, "err remap stale CUDA IPC mapping %#llx+%zu: no device to map the dead allocation on",
                 (unsigned long long)m->va, m->size);
        return CUDA_ERROR_INVALID_VALUE;
    }
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
                              .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev } };
    CUresult r = CUDA_SUCCESS, e;
    const char *what = "granularity";
    if (!dead_gran[dev]) {
        r = CU(cuMemGetAllocationGranularity, &dead_gran[dev], &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
        if (r != CUDA_SUCCESS || !dead_gran[dev]) {
            dead_gran[dev] = 0;
            r = r != CUDA_SUCCESS ? r : CUDA_ERROR_INVALID_VALUE;
            goto fail;
        }
    }
    size_t g = dead_gran[dev], o = 0;
    if (!m->size || m->va % g || m->size % g) {
        snprintf(reply, n, "err remap stale CUDA IPC mapping %#llx+%zu: not whole granules of %zu bytes",
                 (unsigned long long)m->va, m->size, g);
        return CUDA_ERROR_INVALID_VALUE;
    }
    /* The granule map a failure below needs, reserved before anything is
     * created or mapped: out of memory, nothing changes (never abort()). */
    unsigned char *gone = malloc(m->size / g);
    if (!gone) {
        r = CUDA_ERROR_OUT_OF_MEMORY;
        what = "out of memory for its granule map";
        goto fail;
    }
    what = "create the dead allocation";
    if (!dead_h[dev]) {
        if ((r = CU(cuMemCreate, &dead_h[dev], g, &p, 0)) != CUDA_SUCCESS) {
            dead_h[dev] = 0;
            free(gone);
            goto fail;
        }
        rtn_new(dead_h[dev]);  /* a new handle, as at w_import */
    }
    int stuck = 0;  /* granule o was mapped, its access failed, and it did not unmap */
    while (r == CUDA_SUCCESS && o < m->size) {
        what = "map the dead allocation";
        if ((r = REAL(r_map, "cuMemMap")(m->va + o, g, 0, dead_h[dev], 0)) != CUDA_SUCCESS) break;
        what = "set access";
        if ((e = REAL(r_set_access, "cuMemSetAccess")(m->va + o, g, m->acc, m->nacc)) != CUDA_SUCCESS) {
            stuck = REAL(r_unmap, "cuMemUnmap")(m->va + o, g) != CUDA_SUCCESS;
            r = e;
            break;
        }
        o += g;
    }
    if (r != CUDA_SUCCESS) {
        /* A granule that will not unmap stays recorded (gone: the ones
         * unmapped), as dead_unmap leaves one: "remap" refuses, and close
         * or "release" unmaps only what is left. */
        int left = 0;
        memset(gone, 1, m->size / g);
        for (size_t b = 0; b <= o && b < m->size; b += g) {
            if (b < o ? REAL(r_unmap, "cuMemUnmap")(m->va + b, g) == CUDA_SUCCESS : !stuck) continue;
            gone[b / g] = 0, left = 1;
        }
        if (left) m->gone = gone, m->dead = g, m->dead_dev = dev, m->down = 1;
        else free(gone);
        goto fail;
    }
    free(gone);
    m->down = 0;
    m->dead = g;
    m->dead_dev = dev;
    return CUDA_SUCCESS;
fail:
    snprintf(reply, n, "err remap stale CUDA IPC mapping %#llx+%zu: %s: %s", (unsigned long long)m->va, m->size,
             what, errstr(r));
    return r;
}

/* Look up the exporter of an import made before the exporter registered it
 * (mu held: the peers' replies do not need it, and the tool asks one
 * process at a time). */
static void resolve_import(struct imp *im)
{
    unsigned long long key = 0;
    int mc = 0;
    if (im->fab) {
        char req[16 + 2 * sizeof(im->fh.data)] = "whosefab ";
        hex_encode(im->fh.data, sizeof(im->fh.data), req + 9);
        im->peer = find_exporter(req, -1, &key, &mc, &im->unsure);
    } else if (im->uc.kept) {
        im->peer = ucopy_whose(&im->uc, &key, &mc, &im->unsure);
    }
    if (!im->peer) return;
    im->key = key;
    ucopy_drop(&im->uc);
    im->mc = mc;
}

/* The same for a multicast object imported before its creator registered
 * the export (see imp_to_mc). */
static void resolve_mc(struct mcobj *m)
{
    unsigned long long key = 0;
    int mc = 0;
    if (!m->uc.kept) return;
    m->peer = ucopy_whose(&m->uc, &key, &mc, NULL);
    if (!m->peer) return;
    m->key = key;
    ucopy_drop(&m->uc);
}

/* Is the multicast object still in use by the app (mu held)? */
static int mc_live(int i)
{
    if (!mcs[i].app_released) return 1;
    for (int j = 0; j < n_mcmaps; j++) if (mcmaps[j].imp == i) return 1;
    for (int j = 0; j < n_mcbinds; j++) if (mcbinds[j].mc == i) return 1;
    return 0;
}

/* A multicast import can lose its last use by release, unmap or
 * unbind. Keep its unresolved exporter's fd for maps and binds still in
 * the driver, including a map started before imp_to_mc (mu held). */
static void mc_drop_unused(int m)
{
    if (m < 0 || !mcs[m].uc.kept || mc_live(m)) return;
    for (int k = 0; k < n_pends; k++)
        if (pends[k].mc == m || (pends[k].imp >= 0 && pends[k].app_h == mcs[m].app_h &&
                                 pends[k].h == mcs[m].cur_h)) return;
    ucopy_drop(&mcs[m].uc);
}

/* Where memh is mapped here, 0 if nowhere (mu held). */
static CUdeviceptr lmap_va(CUmemGenericAllocationHandle h)
{
    for (int i = 0; i < n_lmaps; i++) if (lmaps[i].h == h) return lmaps[i].va;
    return 0;
}

/* ── Verification (NVSNAP_GPUSHARE_VERIFY=1) ─────────────────────────── */

/* With NVSNAP_GPUSHARE_VERIFY=1, "quiesce" and "resume" log a hash of the
 * contents of every allocation this process shares and of every mapping of
 * another process's allocation, as this process sees it. Across a restore
 * the hashes must not change, and an importer must see what its exporter
 * holds: a mismatch names the allocation a restore lost or mapped wrongly.
 * Off by default: it reads all shared memory. */
static int verify_on(void)
{
    static int on = -1;
    if (on < 0) { const char *e = getenv("NVSNAP_GPUSHARE_VERIFY"); on = e && *e == '1'; }
    return on;
}

/* FNV-1a over size bytes of device memory at va (a context current). */
static int dev_hash(CUdeviceptr va, size_t size, uint64_t *out)
{
    static unsigned char *buf;
    const size_t chunk = 4u << 20;
    if (!buf && !(buf = malloc(chunk))) return -1;
    uint64_t h = 1469598103934665603ULL;
    for (size_t o = 0; o < size; o += chunk) {
        size_t len = size - o < chunk ? size - o : chunk;
        if (CU(cuMemcpyDtoH_v2, buf, va + o, len) != CUDA_SUCCESS) return -1;
        for (size_t i = 0; i < len; i++) { h ^= buf[i]; h *= 1099511628211ULL; }
    }
    *out = h;
    return 0;
}

static unsigned long long fh_prefix(const CUmemFabricHandle *fh)
{
    unsigned long long v = 0;
    memcpy(&v, fh->data, sizeof(v));
    return v;
}

/* Read every mapping of another process's allocation, and with own every
 * allocation this process shares, through this process's mappings; with
 * log, log their hashes (mu held, gates closed). Returns how many were
 * read, -1 without a context; *bytes the total. */
static int scan_shared(const char *phase, int own, int log, size_t *bytes)
{
    int dev = push_any_ctx(), nr = 0;
    *bytes = 0;
    if (dev < 0) { logf_("verify %s: no context", phase); return -1; }
    uint64_t h;
    for (int j = 0; j < n_maps; j++) {
        const struct map *m = &maps[j];
        if (m->down) continue;
        const struct imp *im = &imps[m->imp];
        if (dev_hash(m->va, m->size, &h) < 0) { logf_("verify %s imp va=%#llx: unreadable", phase, (unsigned long long)m->va); continue; }
        nr++, *bytes += m->size;
        if (log)
            logf_("verify %s imp peer=%d key=%llu fab=%d fh=%016llx off=%zu size=%zu hash=%016llx", phase, im->peer, im->key,
                  im->fab, im->fab ? fh_prefix(&im->fh) : 0ULL, m->offset, m->size, (unsigned long long)h);
    }
    for (int j = 0; own && j < n_lmaps; j++) {
        const struct lmap *l = &lmaps[j];
        unsigned long long fh = 0, id = 0;
        for (int x = 0; !id && x < n_xregs; x++) if (xregs[x].va == l->va) id = xregs[x].id;  /* never registers */
        for (int k = 0; k < n_fexps; k++) if (fexps[k].h == l->h) fh = fh_prefix(&fexps[k].fh);
        if (!id && !fh) continue;  /* not shared */
        if (dev_hash(l->va, l->size, &h) < 0) { logf_("verify %s own va=%#llx: unreadable", phase, (unsigned long long)l->va); continue; }
        nr++, *bytes += l->size;
        if (log)
            logf_("verify %s own id=%llu fh=%016llx off=%zu size=%zu hash=%016llx", phase, id, fh, l->off, l->size,
                  (unsigned long long)h);
    }
    pop_ctx(dev);
    return nr;
}

static void verify_log(const char *phase)
{
    size_t b;
    if (verify_on()) scan_shared(phase, 1, 1, &b);
}

/* Diagnostic, between "remap" and "resume" (see NVSNAP_GPUSHARE_RESUME_DIAG
 * in nvsnap-gpu-suspend.c): args "none", "imp" (read every mapping of
 * another process's allocation) or "all" (those and every allocation this
 * process shares: what verify mode reads at resume, without the log). The
 * reply gives the wall-clock time, to order the nodes' resumes. */
static void do_touch(char *reply, size_t n, const char *args)
{
    int imp = !strcmp(args, "imp"), all = !strcmp(args, "all");
    if (!imp && !all && strcmp(args, "none")) { snprintf(reply, n, "err usage: touch none|imp|all"); return; }
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    struct timespec t0, t1, w;
    size_t bytes = 0;
    int nr = 0;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    if (imp || all) nr = scan_shared("touch", all, 0, &bytes);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    clock_gettime(CLOCK_REALTIME, &w);
    pthread_mutex_unlock(&mu);
    double dt = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    if (nr < 0) snprintf(reply, n, "err no context");
    else snprintf(reply, n, "ok read %d mapping(s) (%zu MiB) in %.2fs; at %lld.%03ld", nr, bytes >> 20, dt,
                  (long long)w.tv_sec, w.tv_nsec / 1000000);
}

/* Catching up to a consistent point. Holding every rank's launches at
 * one instant still catches ranks at different places: a rank ahead has
 * launched a collective that waits for the same collective on a rank
 * behind, which the gate holds, so no drain finishes. "hold" closes the
 * launch gate (the memory gate stays open: NCCL's proxy copies serve the
 * kernels in flight). "poll" says whether this process's GPU work has
 * drained. "step", on a drained process, lets one held launch through.
 * The tool steps the drained ranks while any rank is busy, one launch at
 * a time, so the ranks behind catch up and none passes the ones ahead;
 * once every rank has drained at once, "quiesce" finishes. */
static void hold_launches(void)
{
    slock(&gate_mu);
    __atomic_store_n(&lgate.closed, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&mgate.closed, 0, __ATOMIC_SEQ_CST);  /* after a "quiesce": back to holding launches only */
    mgate.pass = 0;
    pthread_cond_broadcast(&gate_cv);
    pthread_mutex_unlock(&gate_mu);
    ibv_unfence();  /* the kernels let through by "step" need NCCL's sends */
    /* Launches only: UCX work a quiesce held runs again (NIXL's transfers
     * through the tool's later rounds), unless "release" took UCX down or
     * a rebuild holds it until its remap. */
    nvsnap_ucx_unquiesce();
}

static void do_hold(char *reply, size_t n)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    held = 0;  /* an "open" from a restore is no longer due */
    hold_launches();
    snprintf(reply, n, "ok held");
    pthread_mutex_unlock(&mu);
}

/* Drained: no launch is in a launch call and a sync started after the
 * last one finished within ms. -1 on a sync error (r). */
static int drained(int ms, CUresult *r)
{
    *r = CUDA_SUCCESS;
    /* A launch let through by "step" and not taken yet still goes to the
     * GPU: not drained until it has. One taken moves its permit to the
     * launches in flight under gate_mu: read both there, so one taken
     * between two reads is not missed. With the permit gone no launch can
     * pass the closed gate until the next "step", which needs the state
     * lock the caller holds. */
    slock(&gate_mu);
    int busy = lgate.pass || __atomic_load_n(&lgate.inflight, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&gate_mu);
    if (busy) return 0;
    if (timed_sync(ms, r, 0) < 0) return 0;
    return *r == CUDA_SUCCESS ? 1 : -1;
}

/* "poll": "ok idle <launches held>" or "ok busy". "step": the same, and
 * on an idle process with launches held, lets one through and waits for
 * its launch call to return: "ok stepped". */
static void do_poll(char *reply, size_t n, int step)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    CUresult r;
    int d = lgate.closed ? drained(step ? 20 : 2, &r) : -2;
    slock(&gate_mu);
    int waiting = lgate.waiting;
    if (d == 1 && step && waiting) lgate.pass = 1, pthread_cond_broadcast(&gate_cv);
    pthread_mutex_unlock(&gate_mu);
    pthread_mutex_unlock(&mu);
    if (d == -2) snprintf(reply, n, "err not held");
    else if (d < 0) snprintf(reply, n, "err synchronize: %s", errstr(r));
    else if (!d) snprintf(reply, n, "ok busy");
    else if (!step || !waiting) snprintf(reply, n, "ok idle %d", waiting);
    else {
        /* Wait for the launch to be taken and its call to return (it may
         * block while the launch queue is full: then a poll says busy). */
        for (int i = 0; i < 1000; i++) {
            slock(&gate_mu);
            int taken = !lgate.pass;
            pthread_mutex_unlock(&gate_mu);
            if (taken && !__atomic_load_n(&lgate.inflight, __ATOMIC_SEQ_CST)) break;
            usleep(1000);
        }
        snprintf(reply, n, "ok stepped");
    }
}

/* ── NCCL's verbs ─────────────────────────────────────────────────────
 * With NCCL_IBVERBS_LIB naming libnvsnap_ibv.so, NCCL's RDMA devices,
 * queue pairs and registrations are destroyed at "release" and created
 * again at "load", on the NICs the process has then; "quiesce" first
 * lets every send NCCL posted complete, and holds NCCL's verbs calls until
 * "release" (or until the process runs again without one: ibv_unfence);
 * "fabmap" adds their
 * new numbers to the exchange and "remap" reconnects them (see
 * nvsnap_ibv.c). */
static struct {
    int (*fence)(char *, size_t), (*suspend)(char *, size_t), (*restore)(char *, size_t), (*map)(FILE *);
    int (*connect)(const char *, char *, size_t), (*count)(void), (*fds)(int *, int);
    void (*open)(void);
    int (*doomed)(void), (*doom_if_fenced)(void);
    void (*gpus)(int, const char (*)[32]);
} ibv;

/* NCCL's RDMA devices open through libnvsnap_ibv (0: none, or not loaded). */
static int ibv_devices(void);

/* Which open file an fd is, not only its number, is told with kcmp
 * (KCMP_FILE): NCCL's RDMA files (nvsnap_ibv_fds) and the fds this process
 * exported (exps). A seccomp profile can deny kcmp (RuntimeDefault does,
 * without CAP_SYS_PTRACE): then nothing here can be told apart, and every
 * check that needs it refuses, named (FD_IDENTITY_TEXT), instead of taking
 * a file on its number alone. kcmp_deny_errno: the first denial, kept (the
 * keeper's kcmp_errno is its own probe). */
#define FD_IDENTITY_TEXT "fd-identity-unavailable"
static int kcmp_deny_errno;

/* 1: a and b are the same open file; 0: not (or one is closed); -1: kcmp
 * was denied (kcmp_deny_errno set). */
static int same_open_file(int a, int b)
{
    pid_t me = getpid();
    long r = syscall(SYS_kcmp, me, me, KCMP_FILE, a, b);
    if (r >= 0) return r == 0;
    if (errno == EBADF) return 0;
    int e = errno, was = 0;
    if (__atomic_compare_exchange_n(&kcmp_deny_errno, &was, e, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST))
        logf_(FD_IDENTITY_TEXT ": kcmp: %s: open files cannot be told apart; a capture of this process is refused",
              strerror(e));
    errno = e;
    return -1;
}

/* libnvsnap_ibv lost proof of NCCL's RDMA files once (its list is -1):
 * no capture of this process goes ahead, for its life, even once NCCL has
 * closed every device. */
static int ibv_tainted(void) { return ibv_devices() >= 0 && ibv.fds && ibv.fds(NULL, 0) < 0; }

/* A capture check that needs kcmp, when it cannot be made, or after
 * libnvsnap_ibv lost proof (ibv_tainted): 1 and the named refusal in
 * reply. */
static int fd_identity_refusal(char *reply, size_t n)
{
    if (ibv_tainted()) {
        snprintf(reply, n, "err " FD_IDENTITY_TEXT " (NCCL's RDMA files were replaced behind its verbs library "
                 "once): this process is never captured");
        return 1;
    }
    /* kcmp denied when the keeper started: the approved fd-identity design
     * (invariant 9) keeps main's behaviour there, recorded as
     * fd-identity-unverified (the keeper's log, "void"'s reply), so a
     * RuntimeDefault pod that captured before still captures. NCCL's
     * files are told by number then (rref_ok), and release's fence counts
     * every RDMA file with nothing left out, kcmp or not. kcmp that worked
     * at the keeper's start and fails now refuses (fd-identity-unproven). */
    if (__atomic_load_n(&kcmp_state, __ATOMIC_SEQ_CST) == -1) return 0;
    int e = __atomic_load_n(&kcmp_deny_errno, __ATOMIC_SEQ_CST);
    if (!e) {
        int fd = open("/dev/null", O_RDONLY | O_CLOEXEC);
        if (fd >= 0 && same_open_file(fd, fd) < 0) e = errno;
        if (fd >= 0) close(fd);
    }
    if (!e) return 0;
    snprintf(reply, n, "err " FD_IDENTITY_TEXT " (kcmp denied: %s; a seccomp profile without it?): NCCL's RDMA files "
             "and exported memory fds cannot be told from other files at the same numbers", strerror(e));
    return 1;
}

/* A "quiesce" leaves NCCL's verbs calls held until "release" (see
 * nvsnap_ibv_fence): every path that lets the app run again without a
 * release lets them run too. Nothing after a release (the library keeps
 * them held until its objects are back). */
static void ibv_unfence(void)
{
    if (ibv_doomed_here) return;
    ibv_fenced_here = 0;
    if (ibv_devices() > 0) ibv.open();
}

/* Pass libnvsnap_ibv each device's PCI bus ID now, by ordinal, from
 * "gpubus" (by the UUID the driver reports, the captured GPU's after a
 * restore onto other GPUs): none when the tool sent none, -1 when any
 * device has none (an incomplete list must not stand for the GPUs). */
static void ibv_gpus(void)
{
    static char ids[MAX_DEV][32];
    int nd = 0;
    if (!ibv.gpus) return;
    if (!n_gbuses) { ibv.gpus(0, NULL); return; }
    if (CU(cuDeviceGetCount, &nd) != CUDA_SUCCESS || nd < 1 || nd > MAX_DEV) { ibv.gpus(-1, NULL); return; }
    for (int j = 0; j < nd; j++) {
        CUdevice d;
        CUuuid u;
        int i = 0;
        if (CU(cuDeviceGet, &d, j) != CUDA_SUCCESS || CU(cuDeviceGetUuid, &u, d) != CUDA_SUCCESS) { ibv.gpus(-1, NULL); return; }
        while (i < n_gbuses && memcmp(gbuses[i].u.bytes, u.bytes, sizeof(u.bytes))) i++;
        if (i == n_gbuses) { ibv.gpus(-1, NULL); return; }
        snprintf(ids[j], sizeof(ids[j]), "%s", gbuses[i].bus);
    }
    ibv.gpus(nd, (const char (*)[32])ids);
}

static int ibv_devices(void)
{
    if (!ibv.count) {
        void *h = dlopen("libnvsnap_ibv.so", RTLD_NOW | RTLD_NOLOAD);
        if (!h) return 0;
        *(void **)&ibv.fence = real_dlsym()(h, "nvsnap_ibv_fence");
        *(void **)&ibv.suspend = real_dlsym()(h, "nvsnap_ibv_suspend");
        *(void **)&ibv.restore = real_dlsym()(h, "nvsnap_ibv_restore");
        *(void **)&ibv.map = real_dlsym()(h, "nvsnap_ibv_map");
        *(void **)&ibv.connect = real_dlsym()(h, "nvsnap_ibv_connect");
        *(void **)&ibv.open = real_dlsym()(h, "nvsnap_ibv_open");
        if (!ibv.fence || !ibv.suspend || !ibv.restore || !ibv.map || !ibv.connect || !ibv.open) return 0;
        /* Optional: without it, the pause checks count NCCL's files too. */
        *(void **)&ibv.fds = real_dlsym()(h, "nvsnap_ibv_fds");
        /* Optional: without it, a refused release is not known to have
         * come after the fence (an older library reopens NCCL's calls). */
        *(void **)&ibv.doomed = real_dlsym()(h, "nvsnap_ibv_doomed");
        *(void **)&ibv.doom_if_fenced = real_dlsym()(h, "nvsnap_ibv_doom_if_fenced");
        /* Optional: without it, the library reads the GPUs' bus IDs from
         * the driver (and an older one matches by position with them). */
        *(void **)&ibv.gpus = real_dlsym()(h, "nvsnap_ibv_gpus");
        *(void **)&ibv.count = real_dlsym()(h, "nvsnap_ibv_count");
        if (!ibv.count) return 0;
    }
    return ibv.count();
}

#ifndef GPUSHARE_RDMA_DIR
#define GPUSHARE_RDMA_DIR "/dev/infiniband/"  /* the host tests name their own */
#endif
#ifndef GPUSHARE_RDMA_EVENT
#define GPUSHARE_RDMA_EVENT "anon_inode:[infinibandevent]"  /* a verbs event file */
#endif
#ifndef GPUSHARE_PROC_SELF
#define GPUSHARE_PROC_SELF "/proc/self"  /* the host tests name one that is not there */
#endif
/* DEVX (mlx5dv) event and command channels: anonymous files a device
 * context makes. Counted, and named in a refusal, but alone they refuse
 * nothing: UCX's IB transport (NIXL) keeps one, and the nixl pause
 * releases what it holds. */
#ifndef GPUSHARE_DEVX_EVENT
#define GPUSHARE_DEVX_EVENT "anon_inode:[devx_async_event]"
#endif
#ifndef GPUSHARE_DEVX_CMD
#define GPUSHARE_DEVX_CMD "anon_inode:[devx_async_cmd]"
#endif

/* RDMA device files this process has open (and verbs event files), and
 * mappings of devices: the dump fails on any; and its DEVX channel files
 * (devx, if not NULL). nccl: leave out NCCL's own,
 * which libnvsnap_ibv holds and "release" closes (nvsnap_ibv_fds): its open
 * files, and mappings of the devices they are, which cannot be told from
 * another user's. The library lists a number only while it is still the
 * file NCCL opened there: a number reused by another file counts. Another
 * user's open file still counts, even on one of
 * those devices. A mapping another user left of one of them after closing
 * its file (rdma-core unmaps at close) is not seen here: the dump fails on
 * it, and the capture rolls back as for any failed dump. */

/* NCCL's files (nvsnap_ibv_fds) in *own (malloc'd; the caller frees it),
 * as many as there are: two per device NCCL and the plugins on
 * libnvsnap_ibv opened, tens of NICs and more. 0 when there are none, or
 * when the list kept growing while it was read (cannot tell: count them
 * all). */
static int nccl_rdma_fds(int **own)
{
    *own = NULL;
    if (ibv_devices() <= 0 || !ibv.fds) return 0;
    for (int cap = 64, tries = 0; tries < 4; tries++) {
        int *a = malloc(cap * sizeof(int));
        if (!a) return 0;
        int n = ibv.fds(a, cap);
        if (n <= 0) { free(a); return 0; }
        if (n <= cap) { *own = a; return n; }
        free(a);
        cap = 2 * n;
    }
    return 0;
}

/* rdma_files with the files in own[n_own] left out. -1 (errno set) when
 * the file table or the mappings could not be read through, or a listed
 * file could not be looked at (other than one closed meanwhile): the
 * counts then prove nothing. */
static int rdma_task_tables(int *n_open, int *n_devx, pid_t skip);
static int rdma_scan(int *open, int *mapped, int *devx, const int *own, int n_own)
{
    static const size_t dl = sizeof(GPUSHARE_RDMA_DIR) - 1;
    int n_devs = 0, dx = 0;
    char (*devs)[128] = NULL, p[sizeof(GPUSHARE_PROC_SELF "/fd/") + NAME_MAX], l[256];
    *open = *mapped = 0;
    if (devx) *devx = 0;
    /* NCCL's devices: no more than its files. */
    if (n_own > 0 && !(devs = malloc(n_own * sizeof(*devs)))) return -1;
    DIR *d = opendir(GPUSHARE_PROC_SELF "/fd");
    if (!d) { free(devs); return -1; }
    errno = 0;
    for (struct dirent *e; (e = readdir(d)); errno = 0) {
        if (e->d_name[0] == '.') continue;  /* "." and ".." */
        snprintf(p, sizeof(p), GPUSHARE_PROC_SELF "/fd/%s", e->d_name);
        ssize_t k;
        while ((k = readlink(p, l, sizeof(l) - 1)) < 0 && errno == EINTR) {}
        if (k < 0 && errno == ENOENT) continue;  /* closed since it was listed */
        if (k <= 0) {
            int err = k < 0 ? errno : EIO;
            closedir(d);
            free(devs);
            errno = err;
            return -1;
        }
        l[k] = 0;
        if (!strcmp(l, GPUSHARE_DEVX_EVENT) || !strcmp(l, GPUSHARE_DEVX_CMD)) { dx++; continue; }
        int dev = !strncmp(l, GPUSHARE_RDMA_DIR, dl);
        if (!dev && strcmp(l, GPUSHARE_RDMA_EVENT)) continue;
        int fd = atoi(e->d_name), mine = 0;
        for (int i = 0; !mine && i < n_own; i++) mine = own[i] == fd;
        mine = mine && rref_ok(fd);  /* the number is NCCL's: is the file still? (invariant 9) */
        if (!mine) { (*open)++; continue; }
        if (!dev) continue;
        int seen = (size_t)k >= sizeof(devs[0]);  /* too long to keep: its mappings count */
        for (int i = 0; !seen && i < n_devs; i++) seen = !strcmp(devs[i], l);
        if (!seen && n_devs < n_own) memcpy(devs[n_devs++], l, k + 1);
    }
    int e = errno;
    closedir(d);
    if (e) { free(devs); errno = e; return -1; }
    /* And each thread's own file table, if one has one (the keeper's
     * holds its references by design: left out). */
    int to, tx;
    if (rdma_task_tables(&to, &tx, __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST)) < 0) { free(devs); return -1; }
    *open += to;
    dx += tx;
    FILE *f = fopen(GPUSHARE_PROC_SELF "/maps", "re");
    if (!f) { free(devs); return -1; }
    while (fgets(p, sizeof(p), f)) {
        char *s = strstr(p, " " GPUSHARE_RDMA_DIR);
        if (!s) continue;
        s[strcspn(s, "\n")] = 0;
        int mine = 0;
        for (int i = 0; !mine && i < n_devs; i++) mine = !strcmp(devs[i], s + 1);
        *mapped += !mine;
    }
    int bad = ferror(f);
    fclose(f);
    free(devs);
    if (devx) *devx = dx;
    return bad ? (errno = EIO, -1) : 0;
}

/* Advisory (design 4188-4189 R3): NCCL's own files are left out by
 * identity (libnvsnap_ibv lists the numbers of the files its contexts hold,
 * checked with kcmp), never by when they were opened. UCX's cannot be told
 * that way and are counted: see rdma_ucx_unknown. -1 (errno set) when the
 * scan could not finish: see rdma_scan. */
/* Set by rdma_files: NCCL's list of its files kept changing during the
 * scan, so every file was counted, NCCL's too. A count that says nothing
 * of what the process holds, only of a moment: "quiesce" refuses it busy,
 * never with the reply that names RDMA the code holds (which the agent
 * reads as a property of the workload). */
static int rdma_list_changed;

/* How many times rdma_files takes the scan while NCCL's list changes. */
enum { RDMA_SCAN_TRIES = 8 };

/* -1 (errno set) when the scan could not finish: see rdma_scan.
 *
 * NCCL's list is read before the scan and again after it: a scan counts
 * NCCL's files as NCCL's only when the list held still across it. An
 * empty first read is a read like any other: NCCL may open its first
 * context (a device file, its mapping, an event file) during the scan,
 * and those files are not another user's. While the list changes, the
 * scan is taken again, at most RDMA_SCAN_TRIES times; a list that never
 * holds still counts every file (rdma_list_changed). */
static int rdma_files(int *open, int *mapped, int *devx, int nccl)
{
    rdma_list_changed = 0;
    if (!nccl) return rdma_scan(open, mapped, devx, NULL, 0);
    for (int t = 0; t < RDMA_SCAN_TRIES; t++) {
        int *own = NULL, *again = NULL;
        int n = nccl_rdma_fds(&own), r = rdma_scan(open, mapped, devx, own, n);
        int m = r < 0 ? 0 : nccl_rdma_fds(&again);
        int same = r == 0 && m == n && (n == 0 || !memcmp(own, again, n * sizeof(int)));
        free(own);
        free(again);
        if (r < 0) return -1;
        if (same) return 0;
    }
    /* NCCL opened or closed a device at every look: a number in the list
     * may have gone to another user. Count them all. */
    rdma_list_changed = 1;
    return rdma_scan(open, mapped, devx, NULL, 0);
}

/* Every RDMA device file open and every mapping of a device, with nothing
 * left out: the only scan whose result may let a step go on (design
 * 4188-4189 R3). NCCL's list (rdma_files with nccl set) is advisory: it may
 * only refuse early. -1 (errno set) as rdma_scan. */
static int rdma_all(int *open, int *mapped, int *devx) { return rdma_scan(open, mapped, devx, NULL, 0); }

/* UCX contexts are held: their RDMA files cannot be told from another
 * user's before "release" destroys them (nvsnap_ucx.c keeps no list), so
 * an RDMA count taken now proves nothing either way and refuses nothing:
 * the release's fence decides. */
static int rdma_ucx_unknown(void) { return nvsnap_ucx_in_use() > 0; }

/* The fence: release's check of what CRIU cannot dump, for every rank,
 * whatever it uses (NCCL, UCX, both or neither), once the transports have
 * released theirs (external review 2026-12-13 pm). Every open file whose
 * device is an RDMA one (under GPUSHARE_RDMA_DIR, uverbs and rdma_cm; a
 * verbs event file) and every mapping of one, nothing left out (rdma_all):
 * any left was not gpushare's to release, and the release fails. Only
 * those device classes count: any other file (a regular file, a socket, a
 * pipe, /dev/null) is no reason to refuse. GPU device files are not
 * counted: the driver's checkpoint takes them (log_left_to_driver), and
 * the shim's own (import events, exports) are closed above it. Reply set,
 * 1. early: the fence before any memory goes, which refuses only on what it
 * finds; one that cannot look (a full fd table: the scan needs a file)
 * leaves it to the last fence, which fails closed (and runs once the
 * import events, which need none, are retired). */
static int rdma_fence(char *reply, size_t n, int early)
{
    int lo = 0, lm = 0, r = rdma_all(&lo, &lm, NULL);
    if (r < 0 && early) {
        logf_("release: the early fence could not read this process's open files (%s): the last one decides",
              strerror(errno));
        return 0;
    }
    if (r < 0)
        snprintf(reply, n, "err cannot read this process's open files (%s): RDMA left after the release was not "
                 "looked for", strerror(errno));
    else if (lo || lm)
        snprintf(reply, n, "err %d RDMA device file(s) open, %d mapped after the release: not gpushare's to "
                 "release (the app's, or a file taken for NCCL's that was not); CRIU cannot dump them", lo, lm);
    else
        return 0;
    return 1;
}

/* The fence once more, as the last step of "void" (R2, a merge condition
 * of #4188 with #4189): the app's threads are frozen, so what it finds
 * stays as the dump will see it. It closes the gap release's fence leaves
 * open: a verbs device first opened between "quiesce" and the freeze (an
 * NCCL that had none open at "quiesce", so nothing fenced its verbs; the
 * #4189 residual R1), or any RDMA file or mapping made after "release"
 * answered. Such a file is never success: "void" fails, and the capture
 * with it. Frozen threads may hold the allocator's lock, stdio's or the
 * shim's: no malloc, no stdio, no lock, no log. The directory is walked
 * with getdents (each_entry), links read with readlinkat, and the mappings
 * read with read(2) into a buffer on the stack. What the release's fence
 * counts (rdma_all) is counted the same way: device files under
 * GPUSHARE_RDMA_DIR and verbs event files open, mappings of the devices;
 * and DEVX channel files, which release's fence leaves (UCX drops them with
 * its contexts): none may be left for the dump either. */
struct rfz { int open, devx, err, base; pid_t skip; };
#define RDMA_EINTR_TRIES 64
static void rdma_frozen_one(const char *name, int dirfd, void *arg)
{
    struct rfz *z = arg;
    char l[256], b[256];
    ssize_t k;
    int t = 0;  /* EINTR retries, bounded: past RDMA_EINTR_TRIES the file was not looked at */
    while ((k = readlinkat(dirfd, name, l, sizeof(l) - 1)) < 0 && errno == EINTR && ++t < RDMA_EINTR_TRIES) {}
    if (k < 0 && errno == ENOENT) return;  /* closed since it was listed (the control thread's own) */
    if (k <= 0) {
        if (!z->err) z->err = k < 0 ? errno : EIO;
        return;
    }
    l[k] = 0;
    int dx = !strcmp(l, GPUSHARE_DEVX_EVENT) || !strcmp(l, GPUSHARE_DEVX_CMD);
    if (!dx && strncmp(l, GPUSHARE_RDMA_DIR, sizeof(GPUSHARE_RDMA_DIR) - 1) && strcmp(l, GPUSHARE_RDMA_EVENT)) return;
    if (z->base >= 0) {
        /* A thread's own table (rdma_task_tables): what the process table
         * holds at the same number, the same, is counted there (or left
         * out there, as NCCL's). */
        ssize_t m;
        t = 0;  /* unread, it is counted here */
        while ((m = readlinkat(z->base, name, b, sizeof(b) - 1)) < 0 && errno == EINTR && ++t < RDMA_EINTR_TRIES) {}
        if (m == k && !memcmp(b, l, (size_t)k)) return;
    }
    if (dx) z->devx++;
    else z->open++;
}

/* A thread may have a file table of its own (unshare(CLONE_FILES),
 * close_range(CLOSE_RANGE_UNSHARE)): GPUSHARE_PROC_SELF/fd is only the
 * process's (its first thread's). Each other thread's table, by
 * GPUSHARE_PROC_SELF/task/<tid>/fd, counted as rdma_frozen_one does into
 * z (base: the process table, open; skip: a tid left out, the keeper,
 * whose references are its own and accounted). Frozen-safe: getdents,
 * readlinkat, a path on the stack. A thread gone meanwhile is skipped. */
static void rdma_task_one(const char *name, int dirfd, void *arg)
{
    struct rfz *z = arg;
    char p[sizeof(GPUSHARE_PROC_SELF "/task//fd") + 20];
    (void)dirfd;
    if (z->err || atoi(name) <= 0 || atoi(name) == (int)z->skip) return;
    snprintf(p, sizeof(p), GPUSHARE_PROC_SELF "/task/%.20s/fd", name);
    errno = 0;
    if (each_entry(p, rdma_frozen_one, z) < 0 && errno != ENOENT && errno != ESRCH && !z->err)
        z->err = errno ? errno : EIO;
}
static int rdma_task_tables(int *n_open, int *n_devx, pid_t skip)
{
    struct rfz z = { 0, 0, 0, open(GPUSHARE_PROC_SELF "/fd", O_RDONLY | O_DIRECTORY | O_CLOEXEC), skip };
    if (z.base < 0) return -1;
    errno = 0;
    if (each_entry(GPUSHARE_PROC_SELF "/task", rdma_task_one, &z) < 0 && !z.err) z.err = errno ? errno : EIO;
    close(z.base);
    *n_open = z.open;
    *n_devx = z.devx;
    if (z.err) { errno = z.err; return -1; }
    return 0;
}

/* Mappings of RDMA devices in GPUSHARE_PROC_SELF/maps: their count, or -1
 * (errno set). A line longer than the buffer cannot be told: -1. */
static int rdma_frozen_maps(void)
{
    int fd = open(GPUSHARE_PROC_SELF "/maps", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return -1;
    char b[8192];
    size_t have = 0;
    int mapped = 0, err = 0, t = 0;
    for (;;) {
        ssize_t k = read(fd, b + have, sizeof(b) - 1 - have);
        if (k < 0 && errno == EINTR && ++t < RDMA_EINTR_TRIES) continue;
        if (k < 0) { err = errno; break; }
        have += (size_t)k;
        b[have] = 0;
        char *s = b, *nl;
        while ((nl = memchr(s, '\n', (size_t)(b + have - s)))) {
            *nl = 0;
            mapped += strstr(s, " " GPUSHARE_RDMA_DIR) != NULL;
            s = nl + 1;
        }
        size_t rest = (size_t)(b + have - s);
        if (k == 0) {  /* the end: a last line without a newline counts too */
            if (rest) mapped += strstr(s, " " GPUSHARE_RDMA_DIR) != NULL;
            break;
        }
        if (rest == sizeof(b) - 1) { err = EIO; break; }
        memmove(b, s, rest);
        have = rest;
    }
    close(fd);
    if (err) { errno = err; return -1; }
    return mapped;
}

/* Reply set, 1: an RDMA file or mapping is left, or the scan could not
 * finish. With NCCL's verbs fenced at "quiesce" and released, this process
 * never runs again (see release_fenced_out; set without its log). */
static int rdma_fence_frozen(char *reply, size_t n)
{
    struct rfz z = { 0, 0, 0, -1, 0 };
    int lm = 0, to, tx;
    errno = 0;
    if (each_entry(GPUSHARE_PROC_SELF "/fd", rdma_frozen_one, &z) < 0 && !z.err) z.err = errno ? errno : EIO;
    if (!z.err && rdma_task_tables(&to, &tx, 0) < 0) z.err = errno ? errno : EIO;
    else if (!z.err) z.open += to, z.devx += tx;
    if (!z.err && (lm = rdma_frozen_maps()) < 0) z.err = errno ? errno : EIO;
    if (z.err)
        snprintf(reply, n, GPUSHARE_RDMA_LEFT "cannot read this process's open files (errno %d): RDMA left at \"void\" was not "
                 "looked for", z.err);  /* no strerror: its message catalog may lock */
    else if (z.open || lm || z.devx)
        snprintf(reply, n, GPUSHARE_RDMA_LEFT "%d RDMA device file(s) open, %d mapped, %d DEVX channel file(s) at \"void\" (opened "
                 "or mapped after \"release\" answered, or a verbs device first opened between \"quiesce\" and the "
                 "freeze); CRIU cannot dump them", z.open, lm, z.devx);
    else
        return 0;
    /* Not a doom, even with NCCL's verbs fenced at quiesce: "release"
     * succeeded, so NCCL's queue pairs were destroyed cleanly and the
     * tool's rollback ("load") re-creates them (#4188 review, P2-1). A
     * release refused after the fence still dooms (do_release). */
    return 1;
}

/* nvsnap_rdma_users.c: the objects that link libibverbs; NCCL GIN or RMA
 * in use, or a net plugin holding RDMA (outside the state lock: they
 * resolve addresses); NIC doorbells registered for GPU access (the state
 * lock held). Reply set, 1. */
static void rdma_owners(char *out, size_t n);
static int nccl_refuse(char *reply, size_t n);
static int doorbells_refuse(char *reply, size_t n);
/* GIN or RMA plugin contexts, or DEVX objects made through dlsym, live or
 * under way (no address resolved: the state lock may be held). Reply set,
 * 1. */
static int gin_refuse(char *reply, size_t n);

/* Hold launches, drain GPU work, and check that "release" can drop every
 * shared mapping. Separate from "release" so that a busy or refusing
 * process leaves every process's mappings untouched. */
/* Memory exported as a fabric handle that "release" does not save and
 * free (xd_probe: what it saves comes back new at "load") is replaced at
 * "load" before it is exported again (see replace_alloc). One "release"
 * cannot save (device memory no GPU has access to) or "load" cannot
 * replace (mapped at two addresses, or host memory no GPU maps) would fail
 * after the workload has stopped. So "quiesce" refuses it, and "release"
 * asks again before it changes anything: the app may map memory in
 * between (mu held; the reason in reply, else reply is left empty). */
/* "release" copies device memory in its own GPU's context (xd_probe:
 * sv.dev), so that GPU, not just any, must have access to the mapping. */
static int owner_access(const struct xdrop *x)
{
    for (int a = 0; a < x->na; a++)
        if (x->acc[a].location.type == CU_MEM_LOCATION_TYPE_DEVICE && x->acc[a].location.id == x->prop.location.id)
            return 1;
    return 0;
}

/* Does id name a shared allocation still mapped here (mu held)? */
static int id_live(unsigned long long id)
{
    for (int x = 0; x < n_xregs; x++)
        if (xregs[x].id == id) return xregs[x].va || xregs[x].h;
    return 0;
}

/* What "release" can save and "load" give back is only what the shim's own
 * records prove (invariants 5, 9): a shared allocation (one with an id) in
 * its base shape, the app's one reference to it as it was created, and
 * imports whose exporter is known. Anything else refuses, and the process
 * starts cold: nothing is touched (mu held; the reason in reply). */
/* Is unkept export i still live (mu held)? An id-less one is removed at
 * its release; one with an id lives while its id is registered (a
 * multicast object's: while its creator's object lives). */
static int unkept_exp_live(int i)
{
    if (!exps[i].id) return 1;
    if (exps[i].mc) {
        for (int k = 0; k < n_mcs; k++)
            if (mcs[k].creator && mcs[k].key == exps[i].id) return !mcs[k].dead && mc_live(k);
        return 0;
    }
    for (int x = 0; x < n_xregs; x++) if (xregs[x].id == exps[i].id) return 1;
    return 0;
}

/* An object whose handoff to the keeper failed (uerr) and still lives:
 * the app's copies of it could not be told at "void". Refused, naming it;
 * the refusal goes with the object (mu held; rmu after it). */
static void refuse_unkept(char *reply, size_t n)
{
    char w[120];
    for (int i = 0; !reply[0] && i < n_exps; i++)
        if (exps[i].slot < 0 && exps[i].uerr && unkept_exp_live(i)) {
            unkept_why(exps[i].uerr, w, sizeof(w));
            snprintf(reply, n, "err unkept export (%s %llu): its fd's handoff to the keeper failed (%s), so the app's "
                     "copies of it cannot be told", exps[i].id ? "id" : "handle",
                     exps[i].id ? exps[i].id : (unsigned long long)exps[i].h, w);
        }
    for (int i = 0; !reply[0] && i < n_imps; i++)
        if (!imps[i].released && imp_live(i) && !imps[i].peer && !imps[i].uc.kept && imps[i].uc.uerr) {
            unkept_why(imps[i].uc.uerr, w, sizeof(w));
            snprintf(reply, n, "err unkept import of handle %llu: its fd's handoff to the keeper failed (%s), so its "
                     "exporter cannot be asked", (unsigned long long)imps[i].app_h, w);
        }
    slock(&rmu);
    for (int i = 0; !reply[0] && i < n_rrefs; i++)
        if (rrefs[i].slot < 0 && rrefs[i].uerr) {
            unkept_why(rrefs[i].uerr, w, sizeof(w));
            snprintf(reply, n, "err unkept verbs file %d: its handoff to the keeper failed (%s), so it cannot be "
                     "told from another file at that number", rrefs[i].fd, w);
        }
    pthread_mutex_unlock(&rmu);
}

static void shared_refusal(char *reply, size_t n)
{
    int remote_ok = fabric_path();
    refuse_unkept(reply, n);
    /* Not asked of the driver: a handle the app may have freed is never
     * passed to it (see export_id). */
    /* Unmapped while the app holds it (changed): the driver's checkpoint
     * keeps the memory, but the id is never exported again. A local
     * importer is asked at "quiesce" (xpeers); one on another node, of a
     * fabric handle of it, cannot be, so that refuses here. */
    for (int x = 0; !reply[0] && x < n_xregs; x++)
        for (int k = 0; xregs[x].changed && !reply[0] && k < n_fexps; k++)
            if (fexps[k].id == xregs[x].id)
                snprintf(reply, n, "err shared allocation (id %llu) was unmapped while still referenced: a fabric "
                         "handle of it may be mapped on another node, which cannot be asked, and it cannot be "
                         "exported again (cold start)", xregs[x].id);
    for (int k = 0; !reply[0] && k < n_lmaps; k++) {
        const struct rtn *t = rtn_of(lmaps[k].h);
        CUmemGenericAllocationHandle rh = 0;
        int x = 0;
        while (x < n_xregs && (xregs[x].va != lmaps[k].va || xregs[x].h)) x++;
        if (x == n_xregs) continue;
        /* The driver confirms the allocation mapped there is the one
         * tracked; a retain the app has not released, or one not paired
         * with its release, cannot be given back at "load". */
        if (CU(cuMemRetainAllocationHandle, &rh, (void *)(uintptr_t)lmaps[k].va) != CUDA_SUCCESS || rh != lmaps[k].h)
            snprintf(reply, n, "err shared allocation (id %llu) at %#llx is not the allocation mapped there",
                     xregs[x].id, (unsigned long long)lmaps[k].va);
        else if (t && (t->open || t->unproven))
            snprintf(reply, n, "err shared allocation (id %llu) holds a reference the app retained %s: it cannot be "
                     "given back at load (cold start)", xregs[x].id, t->open ? "and has not released" : "while moving it");
        if (rh) REAL(r_release, "cuMemRelease")(rh);
    }
    /* A cuMemAlloc the shim backs (valloc): "release" drops the shim's
     * reference and "load" gives its va new memory, so a handle the app
     * retained would still name the old. A retain released again (NCCL's
     * check) is not held (rtn_held). */
    for (int v = 0; !reply[0] && v < n_vallocs; v++)
        if (!vallocs[v].dropped && rtn_held(vallocs[v].h))
            snprintf(reply, n, "err allocation at %#llx holds a reference the app retained: it cannot be given back "
                     "at load (cold start)", (unsigned long long)vallocs[v].va);
    /* Imports: of this process's own exports, by an id still mapped here;
     * of another node's memory (no exporter here), only on the fabric
     * path, whose session exchanges the new handles. Checked again at
     * "release": the app may import in between. */
    for (int i = 0; !reply[0] && i < n_imps; i++)
        if (imps[i].released || !imp_live(i)) continue;
        else if (rtn_held(imps[i].cur_h))  /* "remap" moves the import, not the app's retained handle */
            snprintf(reply, n, "err import of handle %llu holds a reference the app retained: it cannot be given "
                     "back at load (cold start)", (unsigned long long)imps[i].app_h);
        else if (imps[i].peer == getpid() && !imps[i].mc && !id_live(imps[i].key))
            snprintf(reply, n, "err import of handle %llu: this process's export (id %llu) was freed or unmapped",
                     (unsigned long long)imps[i].app_h, imps[i].key);
        else if (!imps[i].peer && imps[i].unsure)
            snprintf(reply, n, "err busy (a process on this node did not say whether it exported import of handle "
                     "%llu)", (unsigned long long)imps[i].app_h);
        else if (!imps[i].peer && !(imps[i].fab && remote_ok))
            snprintf(reply, n, imps[i].fab ? "err fabric handle import of handle %llu has no exporter on this node "
                     "(memory of another node), and without NVSNAP_GPUSHARE_FABRIC=1 (the fabric path) no session "
                     "re-imports it%s" : "err import of handle %llu has no known exporter%s",
                     (unsigned long long)imps[i].app_h,
                     imps[i].fab || imps[i].uc.kept ? "" : " (the keeper holds no copy of its fd to ask with)");
    for (int i = 0; !reply[0] && i < n_mcs; i++)
        if (!mcs[i].dead && !mcs[i].creator && !mcs[i].peer && !(mcs[i].fab && remote_ok) && mc_live(i))
            snprintf(reply, n, mcs[i].fab ? "err fabric handle multicast import of handle %llu has no creator on this "
                     "node, and without NVSNAP_GPUSHARE_FABRIC=1 (the fabric path) no session re-imports it"
                     : "err multicast import of handle %llu has no known creator",
                     (unsigned long long)mcs[i].app_h);
    for (int i = 0; !reply[0] && i < n_fexps; i++) {
        int k = fexp_lmap(i), save = 0;
        if (k < 0) continue;
        struct xdrop x;
        char why[96];
        CUresult e = xd_probe(k, &x, &save, NULL);
        if (e != CUDA_SUCCESS)
            snprintf(reply, n, "err fabric handle export of allocation %#llx (id %llu): %s",
                     (unsigned long long)lmaps[k].va, fexps[i].id, errstr(e));
        else if (save && x.prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE && !owner_access(&x))
            snprintf(reply, n, "err fabric handle export of allocation %#llx (id %llu) cannot be saved at release: "
                     "%s %d has no access to it", (unsigned long long)lmaps[k].va, fexps[i].id,
                     x.na ? "its GPU" : "no GPU has access to it; its GPU", x.prop.location.id);
        else if (!save && replace_check(k, NULL, why, sizeof(why)) != CUDA_SUCCESS)
            snprintf(reply, n, "err fabric handle export of allocation %#llx (id %llu) cannot be exported again "
                     "at load: %s", (unsigned long long)lmaps[k].va, fexps[i].id, why);
    }
}

static void do_quiesce(char *reply, size_t n)
{
    /* What no release can take back is refused before anything stops: the
     * workload runs on as it was. Named before the state lock is taken:
     * naming takes the loader's lock. */
    char gin[GPUSHARE_REPLY_MAX], who[1024], kw[96];
    /* A keeper that cannot tell the app's copies of its exports: "void"
     * could not run after the release, so nothing is released. */
    int kh = keeper_health(kw, sizeof(kw));
    if (kh) {
        snprintf(reply, n, kh == -2 ? "err busy (keeper: %s)" : "err keeper %s: the app's copies of its exports cannot be told",
                 kw);
        return;
    }
    int gin_refused = nccl_refuse(gin, sizeof(gin));
    rdma_owners(who, sizeof(who));
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    /* Before any gate closes: the workload runs on as if never asked. */
    if (refuse_untracked(reply, n)) { pthread_mutex_unlock(&mu); return; }
    /* Restored and not loaded yet: every recorded start time is still the
     * one before the checkpoint (do_load makes them unknown), so a
     * restored importer would be cleared unasked. Cannot tell (this
     * process's start time unreadable, now or when it was recorded):
     * refused too. */
    char sst;
    unsigned long long snow = 0, swas = __atomic_load_n(&self_start, __ATOMIC_SEQ_CST);
    if (__atomic_load_n(&self_start_unread, __ATOMIC_SEQ_CST) || proc_start(getpid(), &sst, &snow) != 0) {
        snprintf(reply, n, "err this process's start time cannot be read: cannot tell whether it was restored and "
                 "not loaded yet");
        pthread_mutex_unlock(&mu);
        return;
    }
    if (swas && snow != swas) {
        snprintf(reply, n, "err this process was restored and has not been loaded yet (\"load\" first)");
        pthread_mutex_unlock(&mu);
        return;
    }
    if (gin_refused || doorbells_refuse(gin, sizeof(gin))) {
        snprintf(reply, n, "%s", gin);
        pthread_mutex_unlock(&mu);
        return;
    }
    /* Busy: GPU work waits on work a gated thread has not launched yet
     * (e.g. a peer's NCCL kernel). Reopen the gate; the tool retries. If
     * "hold" held the launches, hold them again instead: the tool is
     * catching the ranks up, and this one must not run ahead of its peers,
     * which stay held. */
    held = 0;  /* an "open" from a restore is no longer due */
    int holding = __atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST);
    CUresult r;
    /* Take back a "step" permit not used yet: no launch may pass the gate
     * once quiesce has drained (one already let through counts as
     * inflight, and gate_close waits for it). */
    slock(&gate_mu);
    __atomic_store_n(&lgate.closed, 1, __ATOMIC_SEQ_CST); /* pairs with ucx_dev_enter */
    lgate.pass = mgate.pass = 0;
    pthread_mutex_unlock(&gate_mu);
    /* UCX device lists: checked once the launch gate is closed, which is
     * also what holds new creates (ucx_dev_enter), so a create counts
     * either here or after "resume". */
    if (ucx_dev_refused(reply, n)) {
        if (holding) hold_launches();
        else gate_open();
        pthread_mutex_unlock(&mu);
        return;
    }
    /* Drain without the state lock: a call already past the memory gate
     * (w_map, w_alloc, ...) takes it, and gate_close waits for that call.
     * Only this thread runs commands, so nothing else opens the gates or
     * steps a launch meanwhile; what the calls draining now change is read
     * below, once the lock is taken again with both gates closed. */
    pthread_mutex_unlock(&mu);
    int busy = gate_close(&lgate, 2000) < 0 || timed_sync(2000, &r, 1) < 0 ||
               gate_close(&mgate, 2000) < 0 || timed_sync(2000, &r, 1) < 0;
    if (busy || lock_ctl()) {
        if (holding) hold_launches();
        else gate_open();
        snprintf(reply, n, busy ? "err busy (GPU work did not drain)" : "err busy (state lock)");
        return;
    }
    /* From here no GIN or RMA plugin context and no DEVX object is made
     * until the gates open (nvsnap_rdma_users.c): one made or under way
     * since the check above refuses now, while the workload can run on. */
    reply[0] = 0;
    gin_refuse(reply, n);
    for (int i = 0; i < n_imps; i++) {
        if (!imps[i].peer && !imps[i].released && imp_live(i)) resolve_import(&imps[i]);
        /* A multicast object the app joins is tracked as one (imp_to_mc):
         * remapped as an import, its mapping would wait for every device
         * of the group, this one included, and never return. */
        if (imps[i].mc && !imps[i].released && imp_live(i) && !reply[0])
            snprintf(reply, n, "err import of handle %llu is multicast object %llu of pid %d, which this process "
                     "never joined", (unsigned long long)imps[i].app_h, imps[i].key, imps[i].peer);
    }
    for (int i = 0; i < n_mcs; i++)
        if (!mcs[i].creator && !mcs[i].peer && mcs[i].uc.kept && !mcs[i].dead && mc_live(i)) resolve_mc(&mcs[i]);
    if (r != CUDA_SUCCESS)
        snprintf(reply, n, "err synchronize: %s", errstr(r));
    else if (n_untracked)
        snprintf(reply, n, "err %d mapping(s) or join(s) of memory whose entry was gone are not tracked "
                 "(see the log)", n_untracked);
    else if (n_vfrees)
        snprintf(reply, n, "err %d cuMemFree(s) failed part way and were not retried", n_vfrees);
    else if (n_legacy)
        snprintf(reply, n, "err %d CUDA IPC import(s) of memory not allocated through "
                 "libnvsnap_gpushare (cuMemAlloc >= 2 MiB) cannot be restored", n_legacy);
    if (!reply[0]) shared_refusal(reply, n);
    /* A peer's export this process maps must still be live there: the
     * exporter answers by id ("live"). Here only, not at "release" (the
     * tool asks one process at a time to quiesce, see resolve_import). */
    for (int i = 0; !reply[0] && i < n_imps; i++) {
        char req[48], rep[64] = "";
        if (imps[i].released || !imp_live(i) || imps[i].peer <= 0 || imps[i].peer == getpid() || imps[i].mc) continue;
        snprintf(req, sizeof(req), "live %llu", imps[i].key);
        int rq = request(imps[i].peer, req, -1, rep, sizeof(rep), NULL);
        if (rq == 0 && !strcmp(rep, "err freed ipc") && imp_ipc_only(i)) {
            imps[i].dead_ipc = 1;  /* a stale CUDA IPC mapping (struct imp) */
            continue;
        }
        if (rq < 0 || strcmp(rep, "ok"))
            snprintf(reply, n, "err %simport of handle %llu: its exporter (pid %d) answers \"%.40s\" for id %llu",
                     strstr(rep, "busy") ? "busy (" : "", (unsigned long long)imps[i].app_h, imps[i].peer,
                     rep[0] ? rep : "no reply", imps[i].key);
    }
    /* An export this process freed under a peer's import (xpeers): asked
     * here, where processes quiesce one at a time, so a peer that
     * quiesced earlier (the one whose release would drop the last copy)
     * answers at once. Refused before any rank releases. */
    /* Folded records (xanys) first: each process that may map an id of
     * ours that died or changed (dirty) says which of our ids it still
     * maps, and those are recorded again (and asked below), with the
     * start time of the process that answered, read then. Cleared unasked as a record is: gone,
     * exited, or its pid another process's now (a restore made every
     * start time unknown, see do_load). All asks together are bounded
     * (XANY_ASK_SECS): past that, busy. */
    if (!reply[0] && xanys_lost)
        snprintf(reply, n, "err export importers were not all recorded (out of memory): one may map an export this "
                 "process freed, and cannot be asked (cold start)");
    double ask0 = secs();
    int asked = 0;
    for (int i = n_xanys - 1; !reply[0] && i >= 0; i--) {
        struct xany a = xanys[i];
        if (!a.dirty) continue;
        if (pid_gone(a.pid, a.start, 1)) {
            DEL(xanys, i);
            continue;
        }
        if (asked++ && secs() - ask0 > xany_ask_secs) {
            snprintf(reply, n, "err busy (processes that may map exports of this process did not all answer which "
                     "within %.0f s)", xany_ask_secs);
            break;
        }
        char req[32];
        static char rep[XANY_REPLY];
        rep[0] = 0;
        snprintf(req, sizeof(req), "ids %d", (int)getpid());
        int r = request(a.pid, req, -1, rep, sizeof(rep), NULL);
        if (r < 0 && kill(a.pid, 0) < 0 && errno == ESRCH) {
            DEL(xanys, i);
            continue;
        }
        if (r == 0 && !strcmp(rep, "err many")) {
            snprintf(reply, n, "err pid %d maps more exports of this process than can be recorded (%d): cold start",
                     a.pid, XPEER_MAX);
            break;
        }
        /* "ids", then only ids: digits and spaces, none out of range. */
        int bad = r < 0 || strncmp(rep, "ids", 3) || (rep[3] && rep[3] != ' ') ||
                  strspn(rep + 3, " 0123456789") != strlen(rep + 3);
        char *q = rep + 3, *e;
        errno = 0;
        for (unsigned long long id; !bad && ((id = strtoull(q, &e, 10)) || e != q); q = e)
            if (errno == ERANGE) bad = 1;
        if (bad) {
            snprintf(reply, n, "err busy (pid %d, which may map exports of this process, answers \"%.20s\" when "
                     "asked which)", a.pid, r < 0 ? "no reply" : rep);
            break;
        }
        DEL(xanys, i);
        /* Recorded with the start time of the process that answered, read
         * now (unknown if it cannot be read), never the folded one: the pid
         * may be another process's than the one folded (its /proc entry
         * unreadable at the check above). */
        char st;
        unsigned long long now = 0;
        if (proc_start(a.pid, &st, &now) != 0) now = 0;
        for (q = rep + 3; ; q = e) {
            unsigned long long id = strtoull(q, &e, 10);
            if (e == q) break;
            xpeer_put(id, a.pid, now);
        }
    }
    /* Folded again while asked (a process still maps more ids than the
     * table holds), or lost: not proven. */
    int unasked = 0;
    for (int i = 0; i < n_xanys; i++) unasked += xanys[i].dirty;
    if (!reply[0] && (unasked || xanys_lost))
        snprintf(reply, n, "err %d process(es) map more exports of this process than can be recorded (%d)%s: "
                 "cold start", unasked, XPEER_MAX, xanys_lost ? ", or a record was lost (out of memory)" : "");
    for (int i = n_xpeers - 1; !reply[0] && i >= 0; i--) {
        char req[64], rep[32] = "";
        int changed = 0;
        for (int x = 0; x < n_xregs; x++) changed |= xregs[x].id == xpeers[i].id && xregs[x].changed;
        if (!xpeers[i].dead && !changed) continue;
        /* Gone, exited (a zombie maps nothing), or the pid is another
         * process's now: it maps nothing of ours. */
        if (xpeer_gone(i, 1)) {
            DEL(xpeers, i);
            continue;
        }
        int ipc = xpeers[i].dead && ipc_freed_has(xpeers[i].id);
        snprintf(req, sizeof(req), "maps %d %llu%s", (int)getpid(), xpeers[i].id, ipc ? " ipc" : "");
        int r = request(xpeers[i].pid, req, -1, rep, sizeof(rep), NULL);
        /* "ipc": its only mappings are CUDA IPC opens of memory freed
         * through cuMemFree, which it now maps to the dead allocation at
         * "remap" (struct imp, dead_ipc): nothing of ours is lost. */
        if ((r == 0 && (!strcmp(rep, "no") || (ipc && !strcmp(rep, "ipc")))) ||
            (r < 0 && kill(xpeers[i].pid, 0) < 0 && errno == ESRCH)) {
            DEL(xpeers, i);
            continue;
        }
        if (r == 0 && !strcmp(rep, "yes") && !xpeers[i].dead)
            snprintf(reply, n, "err shared allocation (id %llu) was unmapped while still referenced and pid %d still "
                     "maps it: it cannot be exported to it again (cold start)", xpeers[i].id, xpeers[i].pid);
        else if (r == 0 && !strcmp(rep, "yes"))
            snprintf(reply, n, "err export id %llu was freed by this process while pid %d still maps it: its bytes "
                     "would be lost at release", xpeers[i].id, xpeers[i].pid);
        else
            snprintf(reply, n, "err busy (export id %llu was %s by this process; pid %d, which may still map it, "
                     "answers \"%.20s\")", xpeers[i].id, xpeers[i].dead ? "freed" : "unmapped", xpeers[i].pid,
                     rep[0] ? rep : "no reply");
    }
    for (int i = 0; !reply[0] && i < n_mcbinds; i++) {
        struct mcbind *b = &mcbinds[i];
        if (b->memh && b->memh_released && !(b->ucva = lmap_va(b->memh)))
            snprintf(reply, n, "err memory bound to a multicast object is neither held nor mapped");
    }
    /* The verify log registers nothing (scan_shared: an id names an
     * allocation, never an address); anything else this quiesce could not
     * record refuses now, before the verbs are fenced. */
    if (!reply[0]) {
        verify_log("quiesce");
        refuse_untracked(reply, n);
    }
    /* NCCL's RDMA files and this process's exports are told apart by
     * kcmp: without it, refuse, named, before anything stops. */
    if (!reply[0] && (ibv_devices() > 0 || n_exps > 0 || __atomic_load_n(&kcmp_deny_errno, __ATOMIC_SEQ_CST) ||
                      ibv_tainted()))
        fd_identity_refusal(reply, n);
    /* UCX (NIXL's KV transfers): refuse here what could not be released,
     * hold new UCX work and drain it. Its RDMA files stay until "release",
     * so a quiesce that goes no further leaves UCX as it was. */
    char uq[320] = "";
    if (!reply[0] && nvsnap_ucx_quiesce(uq, sizeof(uq), 2000) < 0) snprintf(reply, n, "%s", uq);
    /* RDMA left in the process but NCCL's (which "release" closes) fails
     * the dump after the workload has stopped: refuse here instead, while
     * it can still run on. The pauses (mx, nixl) have dropped theirs. With
     * UCX contexts held, UCX's cannot be told from others' (rdma_ucx_unknown):
     * nothing is refused on the count, and release's fence decides. */
    int ro, rm, rx;
    if (!reply[0] && rdma_files(&ro, &rm, &rx, 1) < 0)
        snprintf(reply, n, "err cannot read this process's open files (%s): RDMA a dump cannot save was not "
                 "looked for", strerror(errno));
    else if (!reply[0] && (ro || rm) && rdma_list_changed)
        snprintf(reply, n, "err busy (NCCL RDMA files changed during the scan)");
    else if (!reply[0] && (ro || rm) && rdma_ucx_unknown())
        logf_("quiesce: %d RDMA device file(s) open, %d mapped, outside NCCL's verbs library, with UCX contexts "
              "held: UCX's cannot be told from others' before it is released; release's fence decides", ro, rm);
    else if (!reply[0] && (ro || rm)) {
        char dx[48] = "";
        if (rx) snprintf(dx, sizeof(dx), ", %d DEVX event file(s)", rx);
        snprintf(reply, n, "err %d RDMA device file(s) open, %d mapped%s, outside NCCL's verbs library%s%s%s: CRIU "
                 "cannot dump them", ro, rm, dx, who[0] ? " (" : "", who, who[0] ? ")" : "");
    }
    /* NCCL's sends complete while every peer still has its queue pairs. */
    char fq[200];
    if (!reply[0] && ibv_devices() > 0 && ibv.fence(fq, sizeof(fq)) < 0) {
        if (!strncmp(fq, "err not capturable", 18))
            snprintf(reply, n, "%s", fq);  /* for good (shim_oom): not busy, which the tool retries */
        else
            snprintf(reply, n, "err busy (NCCL verbs: %s)", fq + (strncmp(fq, "err ", 4) ? 0 : 4));
    }
    if (reply[0]) {
        if (holding) hold_launches();  /* as found: launches "hold" held stay held; UCX work runs */
        else gate_open();
    }
    else {
        snprintf(reply, n, "ok quiesced");
        ibv_fenced_here = ibv_devices() > 0;
    }
    pthread_mutex_unlock(&mu);
}

static double secs(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

/* The last "release" refused before it changed anything (before NCCL's
 * verbs or any memory), as "err not quiesced" does: its lease stands (see
 * serve; invariant 7). */
static int release_untouched;

/* rdma_fence refused a release (reply set): logged; with NCCL's verbs
 * released, this process never runs again (see ibv_doomed_here). */
static void release_fenced_out(int nccl, char *reply, size_t n)
{
    if (nccl) {
        ibv_doomed_here = 1;
        size_t k = strlen(reply);
        snprintf(reply + k, n - k, "; NCCL's verbs are released: this process cannot run again (replace it)");
    }
    logf_("release: %s", reply + 4);
}

/* args "<store> <ckpt-dir> [cache]": save the cuMemAlloc allocations to a
 * chunk store (see valloc_drop), with a copy in the node cache; NULL: to
 * host memory. */
/* After a successful "release": one line on what the driver checkpoint
 * still takes from this process (mu held). Counts are n/MiB. "maps" are
 * this process's mappings of NVIDIA device files, which include memory
 * the shim never sees (the driver's own, managed, pinned). */
static void log_left_to_driver(void)
{
    static const char *why[] = { "offset", "multi", "valloc", "retained" };
    int nw[4] = { 0 }, ndev = 0, nm[3] = { 0 };
    size_t bw[4] = { 0 }, bm[3] = { 0 };
    unsigned long long pres = 0, pused = 0, gres = 0;
    for (int k = 0; k < n_lmaps; k++) {
        const char *w = xd_why_not(k);
        for (int i = 0; w && i < 4; i++)
            if (!strcmp(w, why[i])) nw[i]++, bw[i] += lmaps[k].size;
    }
    CU(cuDeviceGetCount, &ndev);
    for (int d = 0; d < ndev && d < MAX_DEV; d++) {
        CUmemoryPool pl[2] = { 0 };
        cuuint64_t v;
        CU(cuDeviceGetDefaultMemPool, &pl[0], d);
        CU(cuDeviceGetMemPool, &pl[1], d);
        for (int i = 0; i < 2; i++) {
            if (!pl[i] || (i && pl[1] == pl[0])) continue;
            if (CU(cuMemPoolGetAttribute, pl[i], CU_MEMPOOL_ATTR_RESERVED_MEM_CURRENT, &v) == CUDA_SUCCESS) pres += v;
            if (CU(cuMemPoolGetAttribute, pl[i], CU_MEMPOOL_ATTR_USED_MEM_CURRENT, &v) == CUDA_SUCCESS) pused += v;
        }
        if (CU(cuDeviceGetGraphMemAttribute, d, CU_GRAPH_MEM_ATTR_RESERVED_MEM_CURRENT, &v) == CUDA_SUCCESS) gres += v;
    }
    FILE *f = fopen("/proc/self/maps", "re");
    char line[512];
    while (f && fgets(line, sizeof(line), f)) {
        unsigned long a, b;
        char *p = strstr(line, " /dev/nvidia");
        if (!p || sscanf(line, "%lx-%lx", &a, &b) != 2) continue;
        int i = !strncmp(p + 1, "/dev/nvidiactl", 14) ? 0 : !strncmp(p + 1, "/dev/nvidia-uvm", 15) ? 1 : 2;
        nm[i]++, bm[i] += b - a;
    }
    if (f) fclose(f);
    logf_("left to driver: app cuMem offset=%d/%zu multi=%d/%zu valloc=%d/%zu retained=%d/%zu host=%d/%zu "
          "numa-unmapped=%d/%zu; pools reserved=%llu used=%llu; graph-mem=%llu; "
          "maps nvidiactl=%d/%zu nvidia-uvm=%d/%zu nvidiaN=%d/%zu (MiB)",
          nw[0], bw[0] >> 20, nw[1], bw[1] >> 20, nw[2], bw[2] >> 20, nw[3], bw[3] >> 20, xd_left_host,
          xd_left_host_b >> 20, xd_left_numa, xd_left_numa_b >> 20, pres >> 20, pused >> 20, gres >> 20,
          nm[0], bm[0] >> 20, nm[1], bm[1] >> 20, nm[2], bm[2] >> 20);
}

static void do_release(char *reply, size_t n, const char *args)
{
    release_untouched = 1;
    /* Only the control thread uses pubs. Start a fresh list even if the
     * state lock is busy. A peer that released its import needs a key
     * matching the handle it received on the previous rollback.
     * Repeated "load" calls within this attempt keep the same list. */
    n_pubs = 0;
    if (lock_ctl()) {
        snprintf(reply, n, "err busy (state lock)");
        /* After the fence, the other ranks release now: this one, which
         * could not, must never run again (see ibv_doomed_here). Without
         * the state lock: the library is told on its own (an older one,
         * without the call, keeps the calls held as gpushare never opens
         * them again). */
        if (ibv_fenced_here && !ibv_doomed_here) {
            if (ibv.doom_if_fenced) ibv.doom_if_fenced();
            ibv_doomed_here = 1;
            logf_("release: the state lock is busy after the fence: this process cannot run again");
        }
        return;
    }
    if (refuse_doomed(reply, n)) return;
    /* What an earlier checkpoint took was replaced at its "load", or
     * exports as it is: set again below only if this one completes. */
    for (int i = 0; i < n_lmaps; i++) lmaps[i].ckpt = 0;
    /* A GIN or RMA plugin context or DEVX object: none is made while the
     * process is quiesced, and one under way refused the "quiesce"; checked
     * again before anything goes. First: it names what no release can take
     * back, also after a "hold", which closes the launch gate only. */
    /* As at "quiesce", on the layout this release would save: nothing is
     * changed yet, and the tool's rollback runs "load" (see do_load). It
     * only reads, as "quiesce" does before any gate closes, so it goes
     * before the gate check: its reason says more than "not quiesced". */
    reply[0] = 0;
    if (!gin_refuse(reply, n)) shared_refusal(reply, n);
    if (reply[0]) {
        /* After the fence, as for a busy state lock above. */
        if (ibv_fenced_here && !ibv_doomed_here) {
            if (ibv.doom_if_fenced) ibv.doom_if_fenced();
            ibv_doomed_here = 1;
            logf_("release: %s after the fence: this process cannot run again", reply);
        }
        pthread_mutex_unlock(&mu);
        return;
    }
    /* Both gates: the memory gate keeps out the driver calls made without
     * mu (see "Locking"); "hold" closes only the launch gate. */
    if (!gated || !__atomic_load_n(&mgate.closed, __ATOMIC_SEQ_CST)) {
        snprintf(reply, n, "err not quiesced");
        pthread_mutex_unlock(&mu);
        return;
    }
    /* The GPUs' bus IDs are sent again before every "load" (the tool's
     * remap_all): one from an earlier cycle may name a GPU this process
     * left since, under a UUID the tool no longer sends. */
    n_gbuses = 0;
    release_untouched = 0;  /* past every refusal that changes nothing */
    /* Before any memory goes: NCCL's registrations of it come first. */
    int nccl = ibv_devices() > 0;
    /* UCX's registrations of memory come first too; UCX drained at
     * "quiesce": its release cannot be refused. */
    char uq[320] = "";
    int ucx_had = nvsnap_ucx_in_use() > 0;  /* contexts to release: a refusal after it is not untouched */
    int ur = nvsnap_ucx_release(uq, sizeof(uq));
    if (ur < 0) {
        /* -1: refused before UCX destroyed anything (its stand-in eventfds
         * are made first): the lease stands. -2: UCX is half released and
         * broken for good: the lease ends, as after any change. */
        release_untouched = ur == -1;
        snprintf(reply, n, "%s", uq);
        pthread_mutex_unlock(&mu);
        return;
    }
    if (nccl && ibv.suspend(reply, n) < 0) {
        if (ibv.doomed && ibv.doomed()) {
            ibv_doomed_here = 1;
            logf_("release: NCCL's verbs refused after the fence (%s): this process cannot run again", reply);
        }
        pthread_mutex_unlock(&mu);
        return;
    }
    /* A call of the app since "quiesce" (allocations are not gated) that
     * could not be recorded: what this release drops would not be all
     * there is. Refused after NCCL's verbs went, as its peers' did: the
     * tool's rollback ("load", "remap", "resume") brings them back, as
     * after any failed release; nothing else was dropped. */
    if (refuse_untracked(reply, n)) {
        release_untouched = !nccl && !ucx_had;  /* no verbs suspended, no UCX released: nothing changed */
        pthread_mutex_unlock(&mu);
        return;
    }
    /* UCX and NCCL closed theirs. The fence, early, before any memory
     * goes: RDMA left now is the app's (opened at any time, by any thread,
     * a mapping left after its file closed), or a file the library took for
     * NCCL's (another's open file at both its number and the library's
     * copy, received close-on-exec) was closed in its place. Without NCCL
     * the tool rolls back ("load" makes UCX again). With NCCL, its verbs
     * are gone and cannot run again: fail closed, for good (invariant 5;
     * see ibv_doomed_here). */
    if (rdma_fence(reply, n, 1)) {
        release_fenced_out(nccl, reply, n);
        pthread_mutex_unlock(&mu);
        return;
    }
    virt = 1;  /* handles the app holds are freed from now on */
    store[0] = cache[0] = 0;
    st_written = st_dedup = st_zero = 0;
    if (args) {
        char ckdir[400], path[512];
        if (sscanf(args, "%399s %399s %399s", store, ckdir, cache) < 2) {
            snprintf(reply, n, "err usage: release <store> <ckpt-dir> [cache]");
            store[0] = 0;
            pthread_mutex_unlock(&mu);
            return;
        }
        mkdir(store, 0755);
        snprintf(path, sizeof(path), "%s/chunks", store);
        mkdir(path, 0755);
        mkdir(ckdir, 0755);
        snprintf(path, sizeof(path), "%s/gpu-%d.chunks", ckdir, getpid());
        if (!(chunk_list = fopen(path, "we"))) {
            snprintf(reply, n, "err open %.200s: %s", path, strerror(errno));
            store[0] = 0;
            pthread_mutex_unlock(&mu);
            return;
        }
    }
    /* Each object is marked dropped only once it is: if a step fails, the
     * tool rolls back with "load", "remap" and "resume", which restore
     * exactly what was dropped. */
    CUresult r = CUDA_SUCCESS;
    const char *what = "";
    int dev = push_any_ctx();
    int nm = 0, nmc = 0, dropped = 0;
    for (int i = 0; r == CUDA_SUCCESS && i < n_maps; i++)
        if (!maps[i].down) {
            what = "unmap import";
            r = maps[i].dead ? dead_unmap(&maps[i]) : REAL(r_unmap, "cuMemUnmap")(maps[i].va, maps[i].size);
            if (r == CUDA_SUCCESS) maps[i].down = dropped = 1, maps[i].dead = 0;
            nm++;
        } else if (maps[i].gone) {
            /* Down, but a failed dead_map or dead_unmap left granules of
             * the dead allocation mapped there: unmap them before it is
             * released below. A failure fails "release". */
            what = "unmap what is left of a stale CUDA IPC mapping";
            if ((r = dead_unmap(&maps[i])) == CUDA_SUCCESS) maps[i].dead = 0;
        }
    /* Nothing maps the dead allocations now (see dead_map): ours, never
     * the app's, so the checkpoint must not hold them. */
    for (int d = 0; r == CUDA_SUCCESS && d < MAX_DEV; d++)
        if (dead_h[d]) {
            what = "release the dead allocation";
            if ((r = REAL(r_release, "cuMemRelease")(dead_h[d])) == CUDA_SUCCESS) dead_h[d] = 0;
        }
    for (int i = 0; i < n_mcs; i++) ucopy_drop(&mcs[i].uc);  /* as below */
    for (int i = 0; r == CUDA_SUCCESS && i < n_imps; i++) {
        ucopy_drop(&imps[i].uc);  /* would pin the exporter's memory */
        if (imps[i].released) continue;
        what = "release import";
        /* An import already released and unmapped by the app changes
         * nothing. A mapping it kept was counted by the unmap above. */
        if (!imps[i].app_released) {
            r = REAL(r_release, "cuMemRelease")(imps[i].cur_h);
            if (r == CUDA_SUCCESS) dropped = 1;
        }
        if (r == CUDA_SUCCESS) imps[i].released = 1;
    }
    /* Multicast: unmap, unbind, then drop the object. */
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcmaps; i++) {
        if (mcmaps[i].down) continue;
        what = "unmap multicast";
        if ((r = REAL(r_unmap, "cuMemUnmap")(mcmaps[i].va, mcmaps[i].size)) == CUDA_SUCCESS)
            mcmaps[i].down = dropped = 1;
    }
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcbinds; i++) {
        struct mcbind *b = &mcbinds[i];
        if (b->unbound) continue;
        what = "unbind multicast";
        r = REAL(r_mc_unbind, "cuMulticastUnbind")(mcs[b->mc].cur_h, b->dev, b->mcoff, b->size);
        if (r == CUDA_SUCCESS) b->unbound = dropped = 1;
    }
    /* A creator cannot tell whether its object is still used once the app
     * has let go of it here: by importers in other processes, or by this
     * one through its own export (an entry with peer = our pid). It stays
     * restorable, and is re-created when an importer asks (export_id). */
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcs; i++) {
        if (mcs[i].dead || mcs[i].released) continue;
        int live = mc_live(i);
        if (!live && !mcs[i].creator) {
            /* The app let go of this importer and no longer maps or binds
             * it. A handle we re-imported for it (own) is ours to release;
             * only then is it dead, so a failed release rolls back as is. */
            if (mcs[i].own) {
                what = "release multicast";
                if ((r = REAL(r_release, "cuMemRelease")(mcs[i].cur_h)) != CUDA_SUCCESS) continue;
                mcs[i].own = 0;
            }
            mcs[i].dead = 1;
            continue;
        }
        what = "release multicast";
        if (!mcs[i].app_released || mcs[i].own) {
            r = REAL(r_release, "cuMemRelease")(mcs[i].cur_h);
            if (r == CUDA_SUCCESS) dropped = 1;
        }
        if (r == CUDA_SUCCESS) mcs[i].released = 1, mcs[i].own = 0;
        nmc += live;
    }
    size_t nb = 0;
    double t0 = secs();
    for (int i = 0; r == CUDA_SUCCESS && i < n_vallocs; i++) {
        what = "save allocation";
        r = valloc_drop(&vallocs[i]);
        if (vallocs[i].dropped) dropped = 1;
        nb += vallocs[i].size;
    }
    int nx = 0;
    size_t nxb = 0;
    if (r == CUDA_SUCCESS) {
        what = "save app allocation";
        r = xdrop_save_all(&nx, &nxb);
        nb += nxb;
    }
    if (nx) logf_("release: saved and freed %d allocation(s) of the app (%zu MiB)", nx, nxb >> 20);
    for (int i = 0; i < n_swaps; i++) swaps[i].loaded = 0;
    for (int i = 0; i < n_mcbinds; i++) mcbinds[i].loaded = 0;
    if (r == CUDA_SUCCESS) what = "write chunk list";
    if (chunk_list) {  /* durable before the checkpoint is reported done */
        if (fclose(chunk_list) != 0 && r == CUDA_SUCCESS) r = CUDA_ERROR_FILE_NOT_FOUND;
        chunk_list = NULL;
        int sfd = open(store, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
        if (sfd < 0 || syncfs(sfd) != 0) r = r == CUDA_SUCCESS ? CUDA_ERROR_FILE_NOT_FOUND : r;
        if (sfd >= 0) close(sfd);
    }
    double ts = secs() - t0;
    stage_put();
    for (int i = 0; r == CUDA_SUCCESS && i < n_hregs; i++) {
        if (hregs[i].down) continue;
        what = "unregister host memory";
        r = CU(cuMemHostGetDevicePointer_v2, &hregs[i].dptr, hregs[i].p, 0);
        if (r == CUDA_SUCCESS) r = REAL(r_host_unreg, "cuMemHostUnregister")(hregs[i].p);
        if (r == CUDA_SUCCESS) hregs[i].down = 1;
    }
    /* A later failure still needs "void" before rollback: an export can
     * pin the very memory "load" needs to re-create. Both dropped and nx
     * count an unmap even if the handle release then failed. Retire the
     * export records here under mu. The keeper holds its references until
     * the control thread serves "void" with the app frozen (invariant 9). */
    if (r == CUDA_SUCCESS || dropped || nx) {
        n_exps = 0;
        __atomic_store_n(&void_armed, 1, __ATOMIC_SEQ_CST);
    }
    int ev_bad = -1, ev_err = 0;
    if (r == CUDA_SUCCESS) {  /* our import events (see ioctl): CRIU cannot dump them */
        slock(&imex_mu);
        for (int i = 0; i < (int)(sizeof(evs) / sizeof(evs[0])); i++)  /* closed now, or by the last use */
            if (evs[i].gen && ev_retire(i) < 0 && ev_bad < 0) ev_bad = i, ev_err = errno;
        pthread_mutex_unlock(&imex_mu);
    }
    if (r == CUDA_SUCCESS) log_left_to_driver();
    pop_ctx(dev);
    /* After the last fence every error fails the release (the tool rolls
     * back): never ok with a GPU device file left where the dump sees it. */
    if (r == CUDA_SUCCESS && ev_bad != -1)
        snprintf(reply, n, "err release: import event (slot %d) is in use and its number could not be given the wake (%s): "
                 "the GPU device file stays open there until the call using it returns", ev_bad, strerror(ev_err));
    /* The fence again, last: what was opened or mapped while the memory
     * went. "ok" only with nothing left that CRIU cannot dump. "void"
     * runs it once more with the app's threads frozen (R2). */
    else if (r == CUDA_SUCCESS && rdma_fence(reply, n, 0))
        release_fenced_out(nccl, reply, n);
    else if (r == CUDA_SUCCESS) {
        /* Only a completed release leaves mappings to the checkpoint.
         * A failed event wake or RDMA fence leaves the originals live. */
        for (int i = 0; i < n_lmaps; i++) lmaps[i].ckpt = 1;
        snprintf(reply, n, "ok released %d mapping(s), %d multicast object(s), %d host buffer(s), "
                 "saved %d allocation(s) (%zu MiB) to %s in %.1fs: %zu MiB written, %zu MiB already stored, "
                 "%zu MiB zero", nm, nmc, n_hregs, n_vallocs, nb >> 20, args ? "store" : "memory", ts,
                 (args ? st_written : nb) >> 20, st_dedup >> 20, st_zero >> 20);
    } else snprintf(reply, n, "err release: %s: %s", what, errstr(r));
    pthread_mutex_unlock(&mu);
}

/* Re-create the saved allocations (each process at once; "remap" needs
 * them, and peers' re-imports of them, after this). */
/* cache: this node's cache of the store, NULL for none. */
static CUresult replace_alloc(int k);

/* Prefault: "remap" registers the host buffers "release" unregistered
 * again, and the first process to register memory without pages (a large
 * /dev/shm pool, e.g. ModelExpress's, comes back from a restore empty)
 * allocates and zeroes them: 30-40 s for 600 GiB, while the other ranks
 * wait. "load" is bound by the store's disk, so fault the pages in then,
 * in the background; "remap" waits for it before registering. Chunks are
 * taken from a different start in each process, so that the processes
 * mapping one pool share the work. */
#ifndef MADV_POPULATE_READ
#define MADV_POPULATE_READ 22
#define MADV_POPULATE_WRITE 23
#endif
#define PREFAULT_THREADS 2
#define PREFAULT_CHUNK (64UL << 20)  /* each madvise holds the mmap lock: keep it short */
struct pf_chunk { char *p; size_t len; int ro; };
static struct pf_chunk *pf_chunks;
static size_t pf_n, pf_start, pf_next;
static int pf_err;
static pthread_t pf_t[PREFAULT_THREADS];
static int pf_nt;
static double pf_t0, pf_done[PREFAULT_THREADS];

static void *prefault_main(void *arg)
{
    for (size_t i; (i = __atomic_fetch_add(&pf_next, 1, __ATOMIC_RELAXED)) < pf_n; ) {
        struct pf_chunk *c = &pf_chunks[(pf_start + i) % pf_n];
        if (madvise(c->p, c->len, c->ro ? MADV_POPULATE_READ : MADV_POPULATE_WRITE) != 0)
            __atomic_store_n(&pf_err, errno, __ATOMIC_RELAXED);
    }
    *(double *)arg = secs();
    return NULL;
}

/* Split host buffer i into chunks (madvise wants page-aligned ranges);
 * with out NULL, only count them. */
static size_t pf_split(int i, struct pf_chunk *out)
{
    size_t pg = sysconf(_SC_PAGESIZE), k = 0;
    char *b = (char *)((uintptr_t)hregs[i].p & ~(pg - 1)), *e = (char *)hregs[i].p + hregs[i].size;
    for (char *c = b; c < e; c += PREFAULT_CHUNK, k++)
        if (out)
            out[k] = (struct pf_chunk){ c, (size_t)(e - c) < PREFAULT_CHUNK ? (size_t)(e - c) : PREFAULT_CHUNK,
                                        !!(hregs[i].flags & CU_MEMHOSTREGISTER_READ_ONLY) };
    return k;
}

/* Start faulting in the unregistered host buffers (mu held). */
static void prefault_start(void)
{
    size_t n = 0;
    for (int i = 0; i < n_hregs; i++)
        if (hregs[i].down) n += pf_split(i, NULL);
    if (!n || !(pf_chunks = calloc(n, sizeof(*pf_chunks)))) return;
    pf_n = 0;
    for (int i = 0; i < n_hregs; i++)
        if (hregs[i].down) pf_n += pf_split(i, pf_chunks + pf_n);
    pf_start = (size_t)getpid() * 7919 % pf_n;
    pf_next = 0;
    pf_err = 0;
    pf_t0 = secs();
    for (pf_nt = 0; pf_nt < PREFAULT_THREADS; pf_nt++)
        if (pthread_create(&pf_t[pf_nt], NULL, prefault_main, &pf_done[pf_nt]) != 0) break;
}

/* Wait for the prefault ("remap", mu held): how long it ran (0 if it did
 * not), and how long this waited for it. */
static double prefault_wait(double *ran)
{
    double t = secs();
    *ran = 0;
    for (int i = 0; i < pf_nt; i++) {
        pthread_join(pf_t[i], NULL);
        if (pf_done[i] - pf_t0 > *ran) *ran = pf_done[i] - pf_t0;
    }
    if (pf_nt) {
        if (pf_err) logf_("prefault host memory: %s (registering faults the rest in)", strerror(pf_err));
    }
    pf_nt = 0;
    free(pf_chunks);
    pf_chunks = NULL;
    return secs() - t;
}

/* Set by "load"; from then on UCX route checks read the kernel (see
 * kernel_routes). The process may now be in another pod even when its
 * network namespace has the inode number of the one UCX read its routes in:
 * the kernel hands freed inode numbers out again, so a pod restored onto its
 * capture node can get the captured pod's number back. */
static int routes_restored;

static void do_load(char *reply, size_t n, const char *cache_dir)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    /* A restore keeps pids but changes what /proc says of their start
     * time: every recorded one is unknown now (asked, never cleared).
     * This process's own start time tells a restore from an in-place
     * rollback, whose records stay as they are (a pid reused since is
     * still told by its start time). Unknown counts as a restore. */
    char st;
    unsigned long long now = 0;
    unsigned long long was = __atomic_load_n(&self_start, __ATOMIC_SEQ_CST);
    /* Read every time, even with no baseline (its read at start failed):
     * a read that works now installs one, so quiesce is not refused for
     * good after a transient failure. */
    if (proc_start(getpid(), &st, &now) != 0) now = 0;
    if (!was || !now || now != was) {
        /* Every record that carries a peer's start time. */
        for (int i = 0; i < n_xpeers; i++) xpeers[i].start = 0;
        for (int i = 0; i < n_xanys; i++) xanys[i].start = 0;
    }
    if (now) {
        __atomic_store_n(&self_start, now, __ATOMIC_SEQ_CST);
        __atomic_store_n(&self_start_unread, 0, __ATOMIC_SEQ_CST);
    }
    __atomic_store_n(&routes_restored, 1, __ATOMIC_SEQ_CST);  /* see kernel_routes */
    snprintf(cache, sizeof(cache), "%s", cache_dir ? cache_dir : "");
    imex_resubscribe();  /* before any fabric use (see "IMEX channel") */
    if (!pf_nt) prefault_start();
    st_hit = st_miss = 0;
    int dev = push_any_ctx(), nl = 0;
    size_t nb = 0;
    double t0 = secs();
    CUresult r = CUDA_SUCCESS;
    for (int i = 0; r == CUDA_SUCCESS && i < n_vallocs; i++) {
        if (!vallocs[i].dropped) continue;
        if ((r = valloc_restore(&vallocs[i])) != CUDA_SUCCESS)
            snprintf(reply, n, "err load allocation %#llx+%zu: %s", (unsigned long long)vallocs[i].va,
                     vallocs[i].size, errstr(r));
        nl++;
        nb += vallocs[i].size;
    }
    int nx = 0;
    size_t nxb = 0;
    if (r == CUDA_SUCCESS) r = xdrop_load_all(&nx, &nxb, reply, n);
    nl += nx;
    nb += nxb;
    stage_put();
    for (int i = 0; r == CUDA_SUCCESS && i < n_fexps; i++) {  /* see struct fabmap */
        CUmemFabricHandle old = fexps[i].fh, nf;
        int done = !fexps[i].id;
        for (int k = 0; !done && k < n_pubs; k++) done = !memcmp(pubs[k].cur.data, old.data, sizeof(old.data));
        if (done) continue;
        /* A fabric handle exported again for memory created before the
         * checkpoint does not import (INVALID_VALUE): replace the memory
         * first (see replace_alloc). Multicast objects are re-created. */
        /* Only memory the checkpoint took (ckpt): after a "release" that
         * failed or was refused, the memory it did not drop exports as it
         * is, and allocating a replacement could fail for want of room.
         * One it cannot replace was refused at "quiesce" and "release"
         * (export_id replaces it if the driver says so). */
        int k = fexp_lmap(i);
        /* Freed (no registry entry) or unmapped (va and h 0): export_id
         * would skip it (NOT_FOUND, ILLEGAL_STATE), so it needs no slot. */
        int live = fexps[i].mc;
        for (int x = 0; !live && x < n_xregs; x++) live = xregs[x].id == fexps[i].id && (xregs[x].va || xregs[x].h);
        if (!live) continue;
        /* Before the memory is replaced: an export it could not list would
         * never reach the importers. */
        if (RESERVE(pubs, 1)) {
            r = CUDA_ERROR_OUT_OF_MEMORY;
            snprintf(reply, n, "err export fabric id %llu again: out of memory", fexps[i].id);
            break;
        }
        if (k >= 0 && lmaps[k].ckpt && replace_check(k, NULL, NULL, 0) == CUDA_SUCCESS &&
            (r = replace_alloc(k)) != CUDA_SUCCESS) {
            snprintf(reply, n, "err replace fabric id %llu: %s", fexps[i].id, errstr(r));
            break;
        }
        CUresult e = export_id(fexps[i].id, 1, NULL, &nf);
        if (e == CUDA_ERROR_NOT_FOUND || e == CUDA_ERROR_ILLEGAL_STATE) continue;  /* freed, or changed: refused at quiesce */
        if ((r = e) != CUDA_SUCCESS) {
            snprintf(reply, n, "err export fabric id %llu again: %s", fexps[i].id, errstr(r));
            break;
        }
        PUSH(pubs, ((struct fabmap){ old, nf }));  /* reserved above */
        for (int j = i; j < n_fexps; j++)
            if (!memcmp(fexps[j].fh.data, old.data, sizeof(old.data))) fexps[j].fh = nf;
    }
    char rq[512] = "";
    if (r == CUDA_SUCCESS && ibv_devices() > 0) ibv_gpus();
    if (r == CUDA_SUCCESS && ibv_devices() > 0 && ibv.restore(rq, sizeof(rq)) < 0) {
        snprintf(reply, n, "%s", rq);  /* GPU memory is back: NCCL's registrations of it now */
        r = CUDA_ERROR_UNKNOWN;
    }
    char uq[320];
    /* And UCX's, holding UCX work until "remap" has its peers' new
     * addresses and keys (or "resume"). */
    if (r == CUDA_SUCCESS && nvsnap_ucx_rebuild(uq, sizeof(uq), 1) < 0) {
        snprintf(reply, n, "%s", uq);
        r = CUDA_ERROR_UNKNOWN;
    }
    if (r == CUDA_SUCCESS)
        snprintf(reply, n, "ok loaded %d allocation(s) (%zu MiB) in %.1fs: %zu MiB from cache, %zu MiB from store%s%s",
                 nl, nb >> 20, secs() - t0, st_hit >> 20, st_miss >> 20, rq[0] ? "; NCCL verbs: " : "", rq + (rq[0] ? 3 : 0));
    pop_ctx(dev);
    pthread_mutex_unlock(&mu);
}

/* Write our fabric handles' old -> new list ("load") to path, as hex. */
static void do_fabmap(char *reply, size_t n, const char *path)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    FILE *fp = fopen(path, "we");
    char a[2 * sizeof(((CUmemFabricHandle *)0)->data) + 1], b[sizeof(a)];
    for (int i = 0; fp && i < n_pubs; i++) {
        hex_encode(pubs[i].old.data, sizeof(pubs[i].old.data), a);
        hex_encode(pubs[i].cur.data, sizeof(pubs[i].cur.data), b);
        fprintf(fp, "%s %s\n", a, b);
    }
    int nv = fp && ibv_devices() > 0 ? ibv.map(fp) : 0;  /* NCCL's queue pairs, keys and ports */
    int nu = fp ? nvsnap_ucx_map(fp) : 0;                 /* UCX's addresses and keys */
    /* An earlier write can fail even when the final flush succeeds. */
    int failed = fp && ferror(fp);
    if (!fp || fclose(fp) || failed) snprintf(reply, n, "err write %.200s: %s", path, strerror(failed ? EIO : errno));
    else if (nv == -ENOMEM) snprintf(reply, n, "err out of memory building the verbs exchange");
    else if (nv < 0) snprintf(reply, n, "err the verbs exchange has no single address for a GID NCCL used (see the log)");
    else snprintf(reply, n, "ok %d fabric handle(s), %d verbs line(s), %d UCX line(s)", n_pubs, nv, nu);
    pthread_mutex_unlock(&mu);
}

/* Read the fabric handles of all nodes (mu held). */
static int read_fabmap(const char *path, char *reply, size_t n)
{
    FILE *fp = fopen(path, "re");
    char a[2 * sizeof(((CUmemFabricHandle *)0)->data) + 1], b[sizeof(a)], *line = NULL;
    size_t cap = 0;
    int oerr = fp ? 0 : errno;
    n_fmap = 0;
    nvsnap_ucx_rebind_begin();  /* this exchange's peers only (none when it cannot be read) */
    if (!fp) { snprintf(reply, n, "err read %.200s: %s", path, strerror(oerr)); return -1; }
    /* A line each: fabric handles here, UCX's addresses and keys (long)
     * to nvsnap_ucx.c; NCCL's verbs rows are libnvsnap_ibv's. */
    int bad = 0;
    while (!bad && getline(&line, &cap, fp) > 0) {
        int u = nvsnap_ucx_rebind_line(line);
        struct fabmap m;
        if (u < 0) { bad = 1; continue; }
        if (u || sscanf(line, "%128s %128s", a, b) != 2) continue;
        if (hex_decode(a, m.old.data, sizeof(m.old.data)) || hex_decode(b, m.cur.data, sizeof(m.cur.data))) continue;
        if (RESERVE(fmap, 1)) { bad = 2; continue; }  /* a handle left out would fail its import later, less clearly */
        fmap[n_fmap++] = m;
    }
    /* getline may fail to grow its buffer without setting the stream error. */
    int rerr = !bad && (ferror(fp) || !feof(fp)) ? (errno ? errno : EIO) : 0;
    free(line);
    fclose(fp);
    if (rerr || bad) {
        /* Half an exchange is none: no row of it may rebind a peer later
         * (an endpoint the app makes after a resume). */
        n_fmap = 0;
        nvsnap_ucx_rebind_begin();
        if (rerr) snprintf(reply, n, "err read %.200s: %s", path, strerror(rerr));
        else if (bad == 2) snprintf(reply, n, "err read %.200s: out of memory", path);
        else snprintf(reply, n, "err %.200s: a malformed UCX line", path);
        return -1;
    }
    nvsnap_ucx_rebind_commit();  /* the whole exchange parsed: its rows are the table now */
    /* Peers' UCX addresses and keys are in: endpoints to them work again.
     * One that cannot fails the remap, with UCX work still held. UCX work
     * runs again only once every remap step has succeeded (do_remap). */
    if (nvsnap_ucx_revive(reply, n) < 0) return -1;
    return 0;
}

/* Import again what was exported on another node, by its new fabric
 * handle; fh becomes the new handle. */
static CUresult remote_fetch(CUmemFabricHandle *fh, CUmemGenericAllocationHandle *h, char *rep, size_t n)
{
    for (int i = 0; i < n_fmap; i++)
        if (!memcmp(fmap[i].old.data, fh->data, sizeof(fh->data))) {
            snprintf(rep, n, "ok");
            CUresult r = REAL(r_import, "cuMemImportFromShareableHandle")(h, &fmap[i].cur, CU_MEM_HANDLE_TYPE_FABRIC);
            if (r == CUDA_SUCCESS) {
                rtn_new(*h);  /* a new handle (mu held), as at w_import */
                *fh = fmap[i].cur;
            } else {
                char o[2 * sizeof(fh->data) + 1], c[sizeof(o)];
                hex_encode(fh->data, sizeof(fh->data), o);
                hex_encode(fmap[i].cur.data, sizeof(fmap[i].cur.data), c);
                logf_("import fabric handle %.40s (was %.40s): %s", c, o, errstr(r));
            }
            return r;
        }
    snprintf(rep, n, "err not in the fabric map of the other nodes");
    return CUDA_ERROR_NOT_FOUND;
}

static void do_remap(char *reply, size_t n, const char *fabmap_path)
{
    char rep[256] = "no reply";
    int nm = 0, nh = 0;
    size_t hb = 0;
    CUresult r = CUDA_SUCCESS;
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    /* Where the time goes: host register, imports from this node's
     * processes and from other nodes, map + set access, multicast. */
    double t0 = secs(), t, th = 0, tl = 0, tr = 0, tm = 0, tmc = 0, tpf, tpr;
    int dev = push_any_ctx();
    if (fabmap_path && read_fabmap(fabmap_path, reply, n) < 0) goto out;
    for (int i = 0; i < n_vallocs; i++)
        if ((r = valloc_restore(&vallocs[i])) != CUDA_SUCCESS) {
            snprintf(reply, n, "err restore allocation %#llx+%zu: %s", (unsigned long long)vallocs[i].va,
                     vallocs[i].size, errstr(r));
            goto out;
        }
    tpf = prefault_wait(&tpr);
    t = secs();
    for (int i = 0; i < n_hregs; i++) {
        CUdeviceptr d = 0;
        if (!hregs[i].down) continue;
        hb += hregs[i].size;
        r = REAL(r_host_reg, "cuMemHostRegister_v2")(hregs[i].p, hregs[i].size, hregs[i].flags);
        if (r == CUDA_SUCCESS) r = CU(cuMemHostGetDevicePointer_v2, &d, hregs[i].p, 0);
        if (r == CUDA_SUCCESS && d != hregs[i].dptr) r = CUDA_ERROR_INVALID_VALUE;
        if (r != CUDA_SUCCESS) {
            snprintf(reply, n, "err re-register host %p+%zu (device pointer %#llx -> %#llx): %s", hregs[i].p,
                     hregs[i].size, (unsigned long long)hregs[i].dptr, (unsigned long long)d, errstr(r));
            goto out;
        }
        hregs[i].down = 0;
        nh++;
    }
    th = secs() - t;
    for (int i = 0; r == CUDA_SUCCESS && i < n_imps; i++) {
        struct imp *im = &imps[i];
        if (!im->released) continue;
        int mapped = 0;
        for (int j = 0; j < n_maps; j++) mapped |= maps[j].imp == i;
        if (im->app_released && !mapped) { im->released = 0; continue; }  /* nothing to restore */
        if (im->dead_ipc) {
            /* A stale CUDA IPC mapping (struct imp): its memory is gone,
             * the dead allocation goes there. Proven again: CUDA IPC
             * opens only. */
            if (!imp_ipc_only(i)) {
                snprintf(reply, n, "err import of id %llu from pid %d: freed by its exporter and mapped other than "
                         "by CUDA IPC", im->key, im->peer);
                r = CUDA_ERROR_INVALID_VALUE;
                goto out;
            }
            for (int j = 0; j < n_maps; j++) {
                if (maps[j].imp != i || !maps[j].down) continue;
                if ((r = dead_map(&maps[j], reply, n)) != CUDA_SUCCESS) goto out;
                nm++;
            }
            im->released = 0;
            continue;
        }
        CUmemGenericAllocationHandle h;
        const char *what = "import";
        t = secs();
        r = im->peer > 0 ? refetch(im->peer, im->key, im->fab, &h, rep, sizeof(rep))
                         : remote_fetch(&im->fh, &h, rep, sizeof(rep));
        *(im->peer > 0 ? &tl : &tr) += secs() - t;
        t = secs();
        if (r != CUDA_SUCCESS && !strncmp(rep, "err gone", 8)) {
            /* An import (an fd or fabric handle, or a CUDA IPC open, which
             * is one) holds its own reference: the memory outlived the
             * exporter's last mapping and handle and was live, readable,
             * when "release" dropped it here. The exporter saved nothing
             * for it, so nothing can give it back. Refuse: a restore that
             * answered "ok" would leave the app's mapping empty (13th
             * review). "quiesce" refuses this on this node first (the
             * exporter's "maps", the importer's "live"); the restore fails
             * and the pod starts cold. */
            snprintf(reply, n, "err import of id %llu from pid %d: its exporter freed its last reference while this "
                     "process still held or mapped it; the memory cannot be given back", im->key, im->peer);
            goto out;
        }
        if (r != CUDA_SUCCESS && strncmp(rep, "ok", 2)) {
            snprintf(reply, n, "err export of id %llu from pid %d: %.160s", im->key, im->peer, rep);
            goto out;
        }
        for (int j = 0; r == CUDA_SUCCESS && j < n_maps; j++) {
            if (maps[j].imp != i || !maps[j].down) continue;
            what = "map";
            r = REAL(r_map, "cuMemMap")(maps[j].va, maps[j].size, maps[j].offset, h, 0);
            if (r == CUDA_SUCCESS && maps[j].nacc) {
                what = "set access";
                r = REAL(r_set_access, "cuMemSetAccess")(maps[j].va, maps[j].size, maps[j].acc, maps[j].nacc);
            }
            if (r != CUDA_SUCCESS)
                snprintf(reply, n, "err remap id %llu from pid %d: %s %#llx+%zu: %s", im->key, im->peer,
                         what, (unsigned long long)maps[j].va, maps[j].size, errstr(r));
            else maps[j].down = 0;
            nm++;
        }
        tm += secs() - t;
        if (r != CUDA_SUCCESS) {
            if (!strcmp(what, "import"))
                snprintf(reply, n, "err remap id %llu from pid %d: import: %s", im->key, im->peer, errstr(r));
            goto out;
        }
        im->cur_h = h;
        im->released = 0;
        if (im->app_released) REAL(r_release, "cuMemRelease")(h);  /* mappings hold the memory */
    }
    /* A release that failed after unmapping an import but before releasing
     * it: the handle is still held, map it again. */
    for (int j = 0; r == CUDA_SUCCESS && j < n_maps; j++) {
        struct map *m = &maps[j];
        if (!m->down || imps[m->imp].released) continue;
        if (imps[m->imp].dead_ipc) {
            if ((r = dead_map(m, reply, n)) != CUDA_SUCCESS) goto out;
            nm++;
            continue;
        }
        r = REAL(r_map, "cuMemMap")(m->va, m->size, m->offset, imps[m->imp].cur_h, 0);
        if (r == CUDA_SUCCESS && m->nacc) r = REAL(r_set_access, "cuMemSetAccess")(m->va, m->size, m->acc, m->nacc);
        if (r != CUDA_SUCCESS) {
            snprintf(reply, n, "err map again %#llx+%zu: %s", (unsigned long long)m->va, m->size, errstr(r));
            goto out;
        }
        m->down = 0;
        nm++;
    }
    /* Multicast objects: rejoin now, bind in "resume" (binding blocks until
     * every device of the group has been added, in every process). */
    int nmc = 0;
    t = secs();
    for (int i = 0; i < n_mcs; i++) {
        struct mcobj *m = &mcs[i];
        if (m->dead || !m->released) continue;  /* a creator may be re-created by a peer's request */
        if (m->creator && !mc_live(i)) continue;  /* only importers use it: re-created when one asks */
        nmc++;
        if (m->creator) {
            if ((r = mc_recreate(m)) != CUDA_SUCCESS) {
                snprintf(reply, n, "err re-create multicast id %llu (%d device(s), first %d, %zu bytes, %u in group): %s",
                         m->key, m->ndev, m->ndev ? m->devs[0] : -1, m->prop.size, m->prop.numDevices, errstr(r));
                goto out;
            }
            continue;
        }
        CUmemGenericAllocationHandle h;
        r = m->peer > 0 ? refetch(m->peer, m->key, m->fab, &h, rep, sizeof(rep))
                        : remote_fetch(&m->fh, &h, rep, sizeof(rep));
        if (r != CUDA_SUCCESS && strncmp(rep, "ok", 2)) {
            snprintf(reply, n, "err export of multicast id %llu from pid %d: %.160s", m->key, m->peer, rep);
            goto out;
        }
        for (int d = 0; r == CUDA_SUCCESS && d < m->ndev; d++)
            r = REAL(r_mc_add, "cuMulticastAddDevice")(h, m->devs[d]);
        if (r != CUDA_SUCCESS) {
            snprintf(reply, n, "err rejoin multicast id %llu from pid %d: %s", m->key, m->peer, errstr(r));
            goto out;
        }
        m->cur_h = h;
        m->released = 0;
        m->own = m->app_released;
    }
    tmc = secs() - t;
    snprintf(reply, n, "ok remapped %d mapping(s), %d multicast object(s), "
             "%d host buffer(s) in %.2fs: host register %.2fs (%zu MiB; prefault %.1fs, waited %.1fs), "
             "import %.2fs here + %.2fs remote, map %.2fs, multicast %.2fs", nm, nmc, nh, secs() - t0, th,
             hb >> 20, tpr, tpf, tl, tr, tm, tmc);
    if (ibv_devices() > 0 && ibv.connect(fabmap_path, rep, sizeof(rep)) < 0)
        snprintf(reply, n, "%.*s", (int)n - 1, rep);
    /* UCX's endpoints were revived from the map (read_fabmap); its work
     * runs again only now, with the GPU memory, host registrations,
     * imports and NCCL's connections back. On any failure it stays held,
     * as the rest of the process, and the remap reports it. */
    else if (fabmap_path) nvsnap_ucx_open();
out:
    stage_put();
    pop_ctx(dev);
    pthread_mutex_unlock(&mu);
}

/* Bind multicast memory and map multicast objects again, then let the
 * app's launches through. hold ("resume hold"): keep them held until
 * "open". Across nodes, a process that launches before another node has
 * bound its memory to a multicast object they share loses its writes to
 * that node, and the kernels waiting for them spin: the caller opens once
 * every node has resumed. */
static void do_resume(char *reply, size_t n, int hold)
{
    CUresult r = CUDA_SUCCESS;
    int nb = 0, nm = 0;
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    int dev = push_any_ctx();
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcbinds; i++) {
        struct mcbind *b = &mcbinds[i];
        if (!b->unbound) continue;
        CUmemGenericAllocationHandle mc = mcs[b->mc].cur_h, h = b->memh;
        if (b->memh && b->memh_released)
            r = CU(cuMemRetainAllocationHandle, &h, (void *)b->ucva);
        if (r == CUDA_SUCCESS)
            r = b->memh ? REAL(r_mc_bind_mem, "cuMulticastBindMem")(mc, b->mcoff, h, b->memoff, b->size, b->flags)
                        : REAL(r_mc_bind_addr, "cuMulticastBindAddr")(mc, b->mcoff, b->addr, b->size, b->flags);
        if (b->memh && b->memh_released && h) REAL(r_release, "cuMemRelease")(h);
        if (r != CUDA_SUCCESS)
            snprintf(reply, n, "err rebind multicast id %llu: %s", mcs[b->mc].key, errstr(r));
        else b->unbound = 0;
        nb++;
    }
    for (int i = 0; r == CUDA_SUCCESS && i < n_mcmaps; i++) {
        struct map *m = &mcmaps[i];
        if (!m->down) continue;
        r = REAL(r_map, "cuMemMap")(m->va, m->size, m->offset, mcs[m->imp].cur_h, 0);
        if (r == CUDA_SUCCESS && m->nacc) r = REAL(r_set_access, "cuMemSetAccess")(m->va, m->size, m->acc, m->nacc);
        if (r != CUDA_SUCCESS)
            snprintf(reply, n, "err map multicast %#llx+%zu: %s", (unsigned long long)m->va, m->size, errstr(r));
        else m->down = 0;
        nm++;
    }
    char uq[320];
    if (r == CUDA_SUCCESS && nvsnap_ucx_rebuild(uq, sizeof(uq), 0) < 0) {  /* no "load" since a release */
        snprintf(reply, n, "%s", uq);
        r = CUDA_ERROR_UNKNOWN;
    }
    if (r == CUDA_SUCCESS) {
        verify_log("resume");
        snprintf(reply, n, "ok resumed (%d multicast bind(s), %d multicast mapping(s))%s", nb, nm,
                 hold ? "; launches held until open" : "");
        held = hold;
        ibv_unfence();  /* NCCL's verbs calls run again */
        if (!hold) gate_open();
    }
    pop_ctx(dev);
    pthread_mutex_unlock(&mu);
}

/* After "resume hold": let the app's launches through. */
static void do_open(char *reply, size_t n)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    if (refuse_doomed(reply, n)) return;
    if (held) {
        held = 0;
        gate_open();
        snprintf(reply, n, "ok opened");
    } else snprintf(reply, n, "ok not held");
    pthread_mutex_unlock(&mu);
}

/* Reply to an export request: an fd, or (fab) the fabric handle as hex. */
static void send_export(int s, CUresult r, int fab, int fd, const CUmemFabricHandle *fh, const char *what)
{
    char rep[200];
    if (r != CUDA_SUCCESS) {
        snprintf(rep, sizeof(rep), "err export%s: %s", what, errstr(r));
        msg_send(s, rep, -1);
    } else if (fab) {
        strcpy(rep, "ok ");
        hex_encode(fh->data, sizeof(fh->data), rep + 3);
        msg_send(s, rep, -1);
    } else {
        msg_send(s, "ok", fd);
    }
    if (fd >= 0) close(fd);
}

/* The local allocation fexps[i] exported, by its mapping in lmaps (mu
 * held); -1: a multicast object, or not mapped here. */
static int fexp_lmap(int i)
{
    for (int x = 0; !fexps[i].mc && x < n_xregs; x++)
        if (xregs[x].id == fexps[i].id && !xregs[x].h)
            for (int l = 0; l < n_lmaps; l++)
                if (lmaps[l].va == xregs[x].va) return l;
    return -1;
}

/* Can replace_alloc replace lmaps[k] (mu held)? Its properties in p (if
 * not NULL); otherwise NOT_SUPPORTED, or the driver's error, and the
 * reason in why (if not NULL). "quiesce" asks first (see do_quiesce). */
static CUresult replace_check(int k, CUmemAllocationProp *p, char *why, size_t n)
{
    const struct lmap *l = &lmaps[k];
    CUmemAllocationProp q;
    int nmap = 1;
    if (!p) p = &q;
    for (int j = 0; j < n_lmaps; j++)
        if (j != k && lmaps[j].h == l->h) nmap++;
    if (nmap > 1) {
        if (why) snprintf(why, n, "mapped at %d addresses", nmap);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    /* A map or bind of it in the driver would record the old handle after
     * a replacement (replace_alloc runs with the memory gate open, after
     * "resume"): not now. */
    for (int j = 0; j < n_pends; j++)
        if (pends[j].h == l->h && (pends[j].bind || (pends[j].imp < 0 && pends[j].mc < 0))) {
            if (why) snprintf(why, n, "a map or bind of it is in the driver");
            return CUDA_ERROR_NOT_SUPPORTED;
        }
    if (l->off) {
        if (why) snprintf(why, n, "mapped from offset %zu", l->off);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUresult r = CU(cuMemGetAllocationPropertiesFromHandle, p, l->h);
    if (r != CUDA_SUCCESS) {
        if (why) snprintf(why, n, "properties: %s", errstr(r));
        return r;
    }
    if (p->location.type != CU_MEM_LOCATION_TYPE_DEVICE) {
        if (why) snprintf(why, n, "not device memory");
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    /* Its contents are copied from the mapping in its own GPU's context
     * (replace_alloc): that GPU must have access. */
    CUmemLocation loc = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = p->location.id };
    unsigned long long f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    if (CU(cuMemGetAccess, &f, &loc, l->va) == CUDA_SUCCESS && f != CU_MEM_ACCESS_FLAGS_PROT_NONE)
        return CUDA_SUCCESS;
    if (why) snprintf(why, n, "its GPU %d has no access to it", p->location.id);
    return CUDA_ERROR_NOT_SUPPORTED;
}

/* Driver 610 will not export an allocation of 512 MiB or more that a
 * restored process created before its checkpoint (INVALID_VALUE), while
 * one created afterwards exports. FlashInfer's all-reduce workspace is
 * such an allocation. So the app's allocation mapped by lmaps[k] is
 * replaced (mu held): a new one with the same properties gets its
 * contents and takes its place, and the app's reference to the old one is
 * dropped. Only an allocation mapped once, from offset 0, is replaced. */
static CUresult replace_alloc(int k)
{
    struct lmap *l = &lmaps[k];
    CUmemGenericAllocationHandle old = l->h, nh;
    CUmemAllocationProp p;
    /* The app's handle for old must stand for nh (below): room first,
     * unless a swap of the app's own value moves instead (held). */
    int moves = 0;
    for (int j = 0; j < n_swaps; j++) moves |= swaps[j].cur_h == old && !swaps[j].ret;
    if (!moves && RESERVE(swaps, 1)) return CUDA_ERROR_OUT_OF_MEMORY;
    CUresult r = replace_check(k, &p, NULL, 0);
    if (r != CUDA_SUCCESS) return r;
    CUmemAccessDesc a[MAX_DEV], own = { { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = p.location.id }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    int na = 0, ndev = 0;
    CU(cuDeviceGetCount, &ndev);
    for (int d = 0; d < ndev && d < MAX_DEV; d++) {
        CUmemLocation loc = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = d };
        unsigned long long f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
        if (CU(cuMemGetAccess, &f, &loc, l->va) == CUDA_SUCCESS && f != CU_MEM_ACCESS_FLAGS_PROT_NONE)
            a[na++] = (CUmemAccessDesc){ loc, (CUmemAccess_flags)f };
    }
    int dev = push_dev_ctx(p.location.id);
    CUdeviceptr tmp = 0;
    r = REAL(r_mem_create, "cuMemCreate")(&nh, l->size, &p, 0);
    if (r == CUDA_ERROR_NOT_PERMITTED && (p.requestedHandleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) {
        p.requestedHandleTypes &= ~CU_MEM_HANDLE_TYPE_FABRIC;  /* see "IMEX channel" */
        r = REAL(r_mem_create, "cuMemCreate")(&nh, l->size, &p, 0);
    }
    if (r != CUDA_SUCCESS) goto out;
    rtn_new(nh);
    if ((r = CU(cuMemAddressReserve, &tmp, l->size, 0, 0, 0)) == CUDA_SUCCESS &&
        (r = REAL(r_map, "cuMemMap")(tmp, l->size, 0, nh, 0)) == CUDA_SUCCESS) {
        if ((r = REAL(r_set_access, "cuMemSetAccess")(tmp, l->size, &own, 1)) == CUDA_SUCCESS &&
            (r = CU(cuMemcpyDtoD_v2, tmp, l->va, l->size)) == CUDA_SUCCESS)
            r = CU(cuCtxSynchronize);
        REAL(r_unmap, "cuMemUnmap")(tmp, l->size);
    }
    if (tmp) CU(cuMemAddressFree, tmp, l->size);
    if (r == CUDA_SUCCESS && (r = REAL(r_unmap, "cuMemUnmap")(l->va, l->size)) == CUDA_SUCCESS) {
        if ((r = REAL(r_map, "cuMemMap")(l->va, l->size, 0, nh, 0)) == CUDA_SUCCESS && na)
            r = REAL(r_set_access, "cuMemSetAccess")(l->va, l->size, a, na);
        if (r != CUDA_SUCCESS) {  /* put the old one back */
            REAL(r_unmap, "cuMemUnmap")(l->va, l->size);
            if (REAL(r_map, "cuMemMap")(l->va, l->size, 0, old, 0) != CUDA_SUCCESS ||
                (na && REAL(r_set_access, "cuMemSetAccess")(l->va, l->size, a, na) != CUDA_SUCCESS))
                logf_("replace %#llx: could not map the old allocation back", (unsigned long long)l->va);
        }
    }
    if (r != CUDA_SUCCESS) { REAL(r_release, "cuMemRelease")(nh); goto out; }
    REAL(r_release, "cuMemRelease")(old);
    l->h = nh;
    l->ckpt = 0;
    /* The app's retains of old are now of nh (its values stand for nh,
     * below), so "plan" sees what the app may still hold. */
    struct rtn *t = rtn_of(old);
    if (t) t->h = nh;
    for (int j = 0; j < n_mcbinds; j++)
        if (mcbinds[j].memh == old) mcbinds[j].memh = nh;
    /* The app's values for old now stand for nh; unless only retained
     * ones did, it also holds old itself. */
    int held = 0;
    for (int j = 0; j < n_swaps; j++)
        if (swaps[j].cur_h == old) { swaps[j].cur_h = nh; held |= !swaps[j].ret; }
    if (!held) PUSH(swaps, ((struct swap){ old, nh, 0, 1 }));  /* reserved above; nh is new: not translated again */
out:
    pop_ctx(dev);
    return r;
}

/* Export our allocation or multicast object `id` afresh (mu held, a
 * context current): an fd, or (fab) a fabric handle. NOT_FOUND: freed;
 * ILLEGAL_STATE: unmapped while still referenced (changed), so it cannot
 * be given back, and an importer must not take it as gone. */
static CUresult export_id(unsigned long long id, int fab, int *fd, CUmemFabricHandle *fh)
{
    CUmemAllocationHandleType type = fab ? CU_MEM_HANDLE_TYPE_FABRIC : CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    void *out = fab ? (void *)fh : (void *)fd;
    for (int m = 0; m < n_mcs; m++) {
        if (!mcs[m].creator || mcs[m].key != id || mcs[m].dead) continue;  /* ids are ours */
        CUresult r = CUDA_SUCCESS;
        if (mcs[m].released) r = mc_recreate(&mcs[m]);  /* a peer rejoins before our own "remap" */
        return r == CUDA_SUCCESS ? REAL(r_export, "cuMemExportToShareableHandle")(out, mcs[m].cur_h, type, 0) : r;
    }
    int i = 0;
    while (i < n_xregs && xregs[i].id != id) i++;
    /* Freed, or unmapped (changed): never export a handle we do not hold
     * (the driver crashes), nor retain one at no address. */
    if (i == n_xregs) return CUDA_ERROR_NOT_FOUND;
    if (!xregs[i].va && !xregs[i].h) return CUDA_ERROR_ILLEGAL_STATE;
    for (int v = 0; v < n_vallocs; v++)  /* a peer re-imports before our own "remap" */
        if (xregs[i].va >= vallocs[v].va && xregs[i].va < vallocs[v].va + vallocs[v].size) {
            CUresult r = valloc_restore(&vallocs[v]);
            if (r != CUDA_SUCCESS) return r;
        }
    /* NCCL exports a retained handle and releases it: take our own. */
    CUmemGenericAllocationHandle h = xregs[i].h;
    int retained = !h;
    CUresult r = retained ? CU(cuMemRetainAllocationHandle, &h, (void *)xregs[i].va) : CUDA_SUCCESS;
    if (r == CUDA_SUCCESS)
        r = REAL(r_export, "cuMemExportToShareableHandle")(out, h, type, 0);
    if (retained && h) REAL(r_release, "cuMemRelease")(h);
    if (r == CUDA_ERROR_INVALID_VALUE && retained) {  /* see replace_alloc */
        int k = 0;
        while (k < n_lmaps && lmaps[k].va != xregs[i].va) k++;
        CUresult r2 = k < n_lmaps ? replace_alloc(k) : CUDA_ERROR_NOT_FOUND;
        logf_("export id %llu va %#llx: %s; replaced the allocation: %s", id, (unsigned long long)xregs[i].va,
              errstr(r), errstr(r2));
        if (r2 == CUDA_SUCCESS)
            r = REAL(r_export, "cuMemExportToShareableHandle")(out, lmaps[k].h, type, 0);
    }
    if (getenv("NVSNAP_GPUSHARE_DEBUG")) {
        CUmemAllocationProp p = {0};
        CUmemGenericAllocationHandle ph;
        if (CU(cuMemRetainAllocationHandle, &ph, (void *)xregs[i].va) == CUDA_SUCCESS) {
            CU(cuMemGetAllocationPropertiesFromHandle, &p, ph);
            REAL(r_release, "cuMemRelease")(ph);
        }
        logf_("export id %llu va %#llx (loc %d/%d handles %#x): %s", id, (unsigned long long)xregs[i].va,
              p.location.type, p.location.id, p.requestedHandleTypes, errstr(r));
    }
    return r;
}

/* A peer asks for a fresh export of our shared allocation `id`. */
/* "live ID": a peer that maps our export asks at its "quiesce". */
static void do_live(unsigned long long id, int s)
{
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    int ok = id_live(id);
    for (int m = 0; !ok && m < n_mcs; m++) ok = mcs[m].creator && mcs[m].key == id && !mcs[m].dead;
    if (ok) xpeer_add(id, s);
    int freed = !ok && ipc_freed_has(id);
    pthread_mutex_unlock(&mu);
    msg_send(s, ok ? "ok" : freed ? "err freed ipc" : "err gone", -1);
}

static int cmp_ull(const void *a, const void *b)
{
    unsigned long long x = *(const unsigned long long *)a, y = *(const unsigned long long *)b;
    return x < y ? -1 : x > y;
}

/* "ids PID": which ids of process PID's exports does this process still
 * map (or hold)? As "maps", for every id at once. Each id once: many live
 * imports of one export (aliases of one allocation) are one id, and count
 * once against XPEER_MAX. */
static void do_ids(const char *args, int s)
{
    int pid = 0;
    if (sscanf(args, "%d", &pid) != 1) { msg_send(s, "err usage", -1); return; }
    static char rep[XANY_REPLY];
    size_t at = (size_t)snprintf(rep, sizeof(rep), "ids");
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    unsigned long long *ids = n_imps ? malloc((size_t)n_imps * sizeof(*ids)) : NULL;
    if (n_imps && !ids) {
        pthread_mutex_unlock(&mu);
        msg_send(s, "err out of memory", -1);  /* not "ids": the exporter refuses (busy) */
        return;
    }
    int m = 0, k = 0;
    for (int i = 0; i < n_imps; i++)
        if (imps[i].peer == pid && imps[i].key && !imps[i].released && imp_live(i)) ids[m++] = imps[i].key;
    pthread_mutex_unlock(&mu);
    if (m) qsort(ids, (size_t)m, sizeof(*ids), cmp_ull);
    for (int i = 0; k <= XPEER_MAX && i < m; i++)
        if ((!i || ids[i] != ids[i - 1]) && ++k <= XPEER_MAX)
            at += (size_t)snprintf(rep + at, sizeof(rep) - at, " %llu", ids[i]);
    free(ids);
    /* XANY_REPLY holds XPEER_MAX ids: more could never be recorded. */
    msg_send(s, k <= XPEER_MAX && at < sizeof(rep) ? rep : "err many", -1);
}

/* "maps PID ID": process PID freed its export ID; does this process
 * still map (or hold) its import of it? */
static void do_maps(const char *args, int s)
{
    int pid = 0, at = 0;
    unsigned long long id = 0;
    if (sscanf(args, "%d %llu%n", &pid, &id, &at) != 2) { msg_send(s, "err usage", -1); return; }
    int ipc = !strcmp(args + at, " ipc");  /* the exporter proved it freed id through cuMemFree */
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    int yes = 0, stale = 1;
    for (int i = 0; i < n_imps; i++)
        if (imps[i].peer == pid && imps[i].key == id && !imps[i].released && imp_live(i)) {
            yes = 1;
            stale &= ipc && imp_ipc_only(i);
        }
    for (int i = 0; yes && stale && i < n_imps; i++)
        if (imps[i].peer == pid && imps[i].key == id && !imps[i].released && imp_live(i)) imps[i].dead_ipc = 1;
    pthread_mutex_unlock(&mu);
    msg_send(s, !yes ? "no" : stale ? "ipc" : "yes", -1);
}

static void do_export(unsigned long long id, int fab, int s)
{
    int fd = -1;
    CUmemFabricHandle fh;
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    int dev = push_any_ctx();
    CUresult r = export_id(id, fab, &fd, &fh);
    pop_ctx(dev);
    if (r == CUDA_SUCCESS) xpeer_add(id, s);
    pthread_mutex_unlock(&mu);
    if (r == CUDA_ERROR_NOT_FOUND) msg_send(s, "err gone", -1);
    else send_export(s, r, fab, fd, &fh, "");
}

/* A peer that imported fd asks whether we exported it, and as what. */
static void do_whose(int fd, int s)
{
    char rep[64] = "err not ours";
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    for (int i = 0; i < n_exps; i++) {
        int same = exps[i].id ? exp_same(i, fd) : 0;
        if (same < 0) { snprintf(rep, sizeof(rep), "err unproven"); break; }  /* the importer: unresolved */
        if (same) {
            snprintf(rep, sizeof(rep), "ok %llu%s", exps[i].id, exps[i].mc ? " mc" : "");
            xpeer_add(exps[i].id, s);
            break;
        }
    }
    pthread_mutex_unlock(&mu);
    msg_send(s, rep, -1);
}

/* ... or, for a fabric handle (hex), whether we exported it. */
static void do_whosefab(const char *hex, int s)
{
    char rep[64] = "err not ours";
    CUmemFabricHandle fh;
    if (hex_decode(hex, fh.data, sizeof(fh.data)) < 0) { msg_send(s, "err bad fabric handle", -1); return; }
    if (lock_ctl()) { msg_send(s, "err busy", -1); return; }
    for (int i = 0; i < n_fexps; i++)
        if (fexps[i].id && !memcmp(fexps[i].fh.data, fh.data, sizeof(fh.data))) {
            snprintf(rep, sizeof(rep), "ok %llu%s", fexps[i].id, fexps[i].mc ? " mc" : "");
            xpeer_add(fexps[i].id, s);
            break;
        }
    pthread_mutex_unlock(&mu);
    msg_send(s, rep, -1);
}

/* A peer opens a lazy IPC handle of ours: export the legacy memory now. */
static __typeof__(&cuIpcGetMemHandle) r_ipc_get;
static void do_ipcget(unsigned long long base, int s)
{
    char rep[200];
    CUcontext c = NULL, old;
    CUipcMemHandle h;
    CUresult r = CU(cuPointerGetAttribute, &c, CU_POINTER_ATTRIBUTE_CONTEXT, (CUdeviceptr)base);
    if (r == CUDA_SUCCESS && (r = CU(cuCtxPushCurrent, c)) == CUDA_SUCCESS) {
        r = REAL(r_ipc_get, "cuIpcGetMemHandle")(&h, (CUdeviceptr)base);
        CU(cuCtxPopCurrent, &old);
    }
    if (r != CUDA_SUCCESS) {
        snprintf(rep, sizeof(rep), "err cuIpcGetMemHandle: %s", errstr(r));
    } else {
        memcpy(rep, "ok ", 3);
        hex_encode((const unsigned char *)h.reserved, sizeof(h.reserved), rep + 3);
    }
    msg_send(s, rep, -1);
}

/* A lease on "hold": the tool holds launches for up to its timeout plus a
 * minute while the nodes catch up, and if it dies then (killed, OOM), the
 * gates would stay closed until someone sends "resume". So "hold" takes a
 * pidfd of the process that sent it, and when that process exits the gates
 * open again. "resume hold lease" takes one with the held resume, before it
 * answers: a tool that will send "open" itself (--sync-open) is then never
 * without one while the launches are held, so that its death does not
 * leave the gates closed for good. "lease" takes one alone. A sender
 * already gone when its lease would be taken counts as exited. When no
 * lease can be taken (its pid or pidfd cannot be had), no hold is left
 * without one: the gates open (once the state lock is free), "hold" and
 * "lease" answer an error, and "resume hold lease" answers that it let
 * the launches through ("no lease"). "release" ends the lease (released memory must not be used
 * until "resume"), and so do "resume" and "open". Only the control thread
 * touches it. */
#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434  /* the same on every architecture */
#endif
#ifndef GPUSHARE_PIDFD_OPEN  /* the host tests name their own */
#define GPUSHARE_PIDFD_OPEN(pid) ((int)syscall(SYS_pidfd_open, (pid), 0))
#endif
static int lease_fd = -1;
static pid_t lease_pid;
/* The holder exited while the state lock was busy: the gates are reopened
 * once the lock is free (ctl_main retries about every 3 s: a second's wait,
 * then up to 2 s for the lock). A new "hold", a "release" that got past its
 * checks, or a "resume" or "open" that succeeded takes over the gates and
 * clears it. */
static pid_t expiry_pid;

static void lease_end(void)
{
    shim_fd_close(&lease_fd);
    lease_pid = 0;
}

static int lease_recover(void);

/* Take the lease on the sender of s. 0 when it holds one (or was already
 * gone: its exit is handled as a lease's); else -1, with why, and the
 * gates are opened as if the sender had exited: no hold is left without a
 * lease. */
static int lease_take(int s, char *why, size_t n)
{
    struct ucred c = { .pid = -1 };
    socklen_t l = sizeof(c);
    int fd = -1, gone = 0;
    if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &c, &l) != 0) {
        snprintf(why, n, "SO_PEERCRED: %s", strerror(errno));
        c.pid = -1;
    } else if (lease_fd >= 0 && c.pid == lease_pid) {
        return 0;
    } else {
        lease_end();
        expiry_pid = 0;
        fd = GPUSHARE_PIDFD_OPEN(c.pid);
        gone = fd < 0 && errno == ESRCH;  /* the sender is already gone: as if it exited holding */
        if (fd < 0 && !gone) snprintf(why, n, "pidfd_open: %s", strerror(errno));
    }
    if (fd >= 0) {
        __atomic_store_n(&lease_fd, fd, __ATOMIC_SEQ_CST);
        lease_pid = c.pid;
        return 0;
    }
    if (!gone) logf_("hold: no lease on pid %d (%s): launches are not left held", c.pid, why);
    expiry_pid = c.pid;
    if (lease_recover() < 0)
        logf_("hold: no lease on pid %d, and the state lock is busy: launches stay held until it is free (retrying)",
              c.pid);
    return gone ? 0 : -1;
}

/* After a command that left the launches held for its sender: take the
 * sender's lease, or (none) say so in rep; resumed: the command resumed,
 * which stands, else it fails. */
static void lease_or_open(int s, char *rep, size_t n, int resumed)
{
    char why[128] = "";
    if (lease_take(s, why, sizeof(why)) == 0) return;
    if (resumed) {
        size_t k = strlen(rep);
        snprintf(rep + k, n - k, "; no lease (%s): launches let through", why);
    } else {
        snprintf(rep, n, "err no lease (%s): launches let through", why);
    }
}

/* Reopen the gates after the holder's exit, once the state lock is free.
 * Returns 0 when done, -1 while the lock stays busy (retried). */
static int lease_recover(void)
{
    pid_t pid = expiry_pid;
    if (!pid) return 0;
    if (lock_ctl()) return -1;
    if (ibv_doomed_here) {
        logf_("hold: pid %d, which held the launches, exited: launches stay held (a release was refused after the "
              "fence)", pid);
    } else if (__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST)) {
        gate_open();
        logf_("hold: pid %d, which held the launches, exited: launches run again", pid);
    }
    expiry_pid = 0;
    pthread_mutex_unlock(&mu);
    return 0;
}

/* The process that held the launches exited. */
static void lease_expired(void)
{
    expiry_pid = lease_pid;
    lease_end();
    if (lease_recover() < 0)
        logf_("hold: pid %d exited, but the state lock is busy: launches stay held until it is free (retrying)",
              expiry_pid);
}

/* ── ModelExpress ─────────────────────────────────────────────────────── */

/* ModelExpress (a vLLM weight loader) serves the loaded weights to peers
 * over NIXL/UCX, and holds RDMA state CRIU cannot dump (uverbs device files,
 * memory registrations of the GPU memory "release" frees, queue pairs to
 * peers). Its lifecycle module drops that state (pause_serving) and, once
 * the weights are back, registers them again and republishes under a new
 * worker id (resume_serving), but nothing in vLLM calls them. "mx pause"
 * (before quiesce) and "mx resume" (after open) do, in this process's own
 * Python. Not while launches are held: a Python thread waiting in the gate
 * holds the GIL. Needs ModelExpress >= 0.7: earlier releases keep no load
 * context once loaded, so there is nothing to pause. The reply counts the
 * RDMA device files still open or mapped, and the pause fails on any:
 * CRIU cannot dump them. NCCL's, through libnvsnap_ibv, are left out:
 * "release", right after, closes them (rdma_files).
 *
 * "mx resume HOST": ModelExpress publishes MX_WORKER_HOST, else the
 * address its sockets route from, as the address peers pull from. After a
 * restore into another pod both are the captured pod's address, which the
 * restored process keeps; only the caller knows the new one. HOST becomes
 * MX_WORKER_HOST, which ModelExpress reads again on every publish. */
static const char mx_py[] =
    "def _nvsnap_mx(op, fd, host):\n"
    "    import gc, os, sys\n"
    "    try:\n"
    "        if host:\n"
    "            os.environ['MX_WORKER_HOST'] = host\n"
    "        L = sys.modules.get('modelexpress.engines.vllm.loader')\n"
    "        if L is None:\n"
    "            rep = 'ok no ModelExpress loader'\n"
    "        else:\n"
    "            if not hasattr(L, '_loader_registry'):\n"
    "                raise RuntimeError('needs ModelExpress >= 0.7 '\n"
    "                                   '(earlier releases drop the load context after loading)')\n"
    "            from modelexpress import lifecycle\n"
    "            n = bad = 0\n"
    "            for dev, ld in list(L._loader_registry.items()):\n"
    "                ctx = getattr(ld, '_ctx', None)\n"
    "                if ctx is None or not ctx.p2p_enabled:\n"
    "                    continue\n"
    "                if op == 'pause' and (ctx.nixl_manager or ctx.mx_client):\n"
    "                    lifecycle.pause_serving(ctx)\n"
    "                    L._nixl_managers.pop(dev, None)\n"
    "                    n += 1\n"
    "                elif op == 'resume' and ctx.nixl_manager is None:\n"
    "                    lifecycle.resume_serving(ctx, None)\n"
    "                    if ctx.nixl_manager is None:\n"
    "                        bad += 1\n"
    "                    else:\n"
    "                        L._nixl_managers[dev] = ctx.nixl_manager\n"
    "                        n += 1\n"
    "            gc.collect()\n"
    "            rep = ('err %d of %d not registered again (see the log)' % (bad, n + bad) if bad\n"
    "                   else 'ok %sd %d ModelExpress worker(s)' % (op, n))\n"
    "    except BaseException as e:\n"
    "        rep = 'err %s: %s' % (type(e).__name__, e)\n"
    "    os.write(fd, rep.encode()[:160])\n";

static unsigned ucx_ver[3];
static int ucx_loaded(void);

/* Run fn(op, fd, host EXTRA) from src in this process's Python ("mx",
 * "nixl"); EXTRA is more arguments, from this file only. */
static void do_py(char *reply, size_t n, const char *src, size_t srclen, const char *fn, const char *op,
                  const char *extra)
{
    int (*is_init)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "Py_IsInitialized");
    int (*ensure)(void) = (int (*)(void))dlsym(RTLD_DEFAULT, "PyGILState_Ensure");
    void (*release)(int) = (void (*)(int))dlsym(RTLD_DEFAULT, "PyGILState_Release");
    int (*run)(const char *) = (int (*)(const char *))dlsym(RTLD_DEFAULT, "PyRun_SimpleString");
    char out[320] = "err no result";
    const char *host = !strncmp(op, "resume ", 7) ? op + 7 : "";
    int p[2], fds, maps;
    /* HOST goes into Python source: an IP address or DNS name only (a
     * request is at most 255 bytes). */
    if (strcmp(op, "pause") && strcmp(op, "resume") &&
        (!*host || strlen(host) > 200 || host[strspn(host, "0123456789abcdefghijklmnopqrstuvwxyz"
                                                    "ABCDEFGHIJKLMNOPQRSTUVWXYZ.:-")])) {
        snprintf(reply, n, "err unknown command"); return;
    }
    /* NCCL's RDMA, left to "release", is told from other RDMA by kcmp:
     * without it, refuse before anything is paused. */
    if (!strcmp(op, "pause") && (ibv_devices() > 0 || ibv_tainted()) && fd_identity_refusal(reply, n)) return;
    if (!is_init || !ensure || !release || !run || !is_init()) {
        snprintf(out, sizeof(out), "ok no Python");
    } else if (__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST)) {
        snprintf(reply, n, "err launches are held: %s pause goes before quiesce, %s resume after open", fn, fn);
        return;
    } else if (pipe2(p, O_CLOEXEC) != 0) {
        snprintf(reply, n, "err pipe: %s", strerror(errno));
        return;
    } else {
        size_t len = srclen + 400;
        char *code = malloc(len);
        if (!code) { close(p[0]); close(p[1]); snprintf(reply, n, "err out of memory"); return; }
        snprintf(code, len, "%s_nvsnap_%s('%s', %d, '%s'%s)\ndel _nvsnap_%s\n", src, fn,
                 *op == 'p' ? "pause" : "resume", p[1], host, extra, fn);
        int g = ensure();
        int r = run(code);
        release(g);
        free(code);
        close(p[1]);
        ssize_t k = read(p[0], out, sizeof(out) - 1);
        close(p[0]);
        if (k > 0) out[k] = 0;
        else if (r) snprintf(out, sizeof(out), "err Python raised (see stderr)");
    }
    int scanned = rdma_files(&fds, &maps, NULL, 1) == 0;
    /* RDMA left after a pause (UCX outside ModelExpress, say) fails the
     * dump: fail the pause instead. NCCL's is left to "release"; so is
     * all of it while UCX contexts are held (rdma_ucx_unknown: release's
     * fence decides). A scan that could not finish proves nothing: that
     * fails it too. */
    if (*op == 'p' && scanned && (fds || maps) && rdma_ucx_unknown()) {
        snprintf(reply, n, "%s; %d RDMA device file(s) open, %d mapped, with UCX contexts held (release's fence decides)", out,
                 fds, maps);
        return;
    }
    if (*op == 'p' && !scanned && !strncmp(out, "ok ", 3))
        snprintf(reply, n, "err cannot read this process's open files (%s): RDMA device files were not looked "
                 "for (%s)", strerror(errno), out + 3);
    else if (*op == 'p' && (fds || maps) && rdma_list_changed && !strncmp(out, "ok ", 3))
        /* A count of a scan that never held still: as quiesce's. */
        snprintf(reply, n, "err busy (NCCL RDMA files changed during the scan)");
    else if (*op == 'p' && (fds || maps) && !strncmp(out, "ok ", 3))
        snprintf(reply, n, "err %d RDMA device file(s) still open, %d mapped (%s): CRIU cannot dump them",
                 fds, maps, out + 3);
    else
        snprintf(reply, n, "%s; %d RDMA device file(s) open, %d mapped", out, fds, maps);
}

/* ── NIXL KV transfer (vLLM disaggregated prefill/decode) ────────────── */

/* vLLM's NixlConnector (pull mode) moves KV between prefill and decode
 * engines over NIXL/UCX, and over RDMA holds what CRIU cannot dump. vLLM
 * creates its NIXL agent once and has no call to drop it, so "nixl pause"
 * does it from outside, through vLLM's own functions: in the engine-core
 * process it stops taking new requests, waits (up to 60 s) until no KV
 * transfer is in flight, stops the handshake listener and shuts down the
 * connector on every TP worker (which frees the NIXL agent and its memory
 * registrations); in a TP worker process it waits until the engine has
 * done so. If that fails, or a worker still has RDMA device files open
 * afterwards (other than NCCL's through libnvsnap_ibv, which "release"
 * closes), the engine resumes. "nixl resume [HOST]"
 * creates the connectors again on the same KV memory under a new engine
 * id, so peers handshake with it afresh instead of using the queue pairs
 * and keys they cached, restarts the listener (on HOST, the pod's new IP,
 * when given) and takes requests again. Requests that reached a paused
 * decode engine are prefilled locally if the pause outlasted a third of
 * prefill's hold on their KV (kv_lease_duration): the prefill side may have
 * reused those blocks. Only the pull connector with KV in GPU memory is
 * handled. Not while launches are held, as for "mx". */
static const char nixl_py[] =
    "def _nvsnap_nixl(op, fd, host, ucx):\n"
    "    import os, queue, sys, threading, time, uuid\n"
    "\n"
    "    def conn():\n"
    "        st = sys.modules.get('vllm.distributed.kv_transfer.kv_transfer_state')\n"
    "        if st is None or not st.has_kv_transfer_group():\n"
    "            return None\n"
    "        from vllm.distributed.kv_transfer.kv_connector.v1.nixl import connector as m\n"
    "        c = st.get_kv_transfer_group()\n"
    "        if not isinstance(c, m.NixlBaseConnector):\n"
    "            return None\n"
    "        if not isinstance(c, m.NixlPullConnector):\n"
    "            raise RuntimeError('%s is not handled, only NixlPullConnector' % type(c).__name__)\n"
    "        return c\n"
    "\n"
    "    def w_busy(_w):\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        w = get_kv_transfer_group().connector_worker\n"
    "        return 0 if w is None else (len(w._recving_transfers) + len(w._reqs_to_send)\n"
    "                                    + len(w._handshake_futures))\n"
    "\n"
    "    def w_release(_w):\n"
    "        import gc\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        c = get_kv_transfer_group()\n"
    "        w = c.connector_worker\n"
    "        if w is None:\n"
    "            return 0\n"
    "        if w.use_host_buffer:\n"
    "            raise RuntimeError('KV in a host buffer is not handled')\n"
    "        c._nvsnap_kv, c._nvsnap_cls = w.device_kv_caches, type(w)\n"
    "        try:\n"
    "            w._handshake_initiation_executor.shutdown(wait=True)\n"
    "            if hasattr(w, '_finish_shutdown'):\n"
    "                w._finish_shutdown()\n"
    "            else:\n"
    "                # vLLM before 0.31: one shutdown() releases the same handles\n"
    "                # (no host buffer: refused above; its executor is stopped).\n"
    "                w.shutdown()\n"
    "        finally:\n"
    "            # Dropped even after a failed shutdown, so every worker comes back\n"
    "            # under the same new engine id; \"released\" is set only once the\n"
    "            # agent is freed, which is what a waiting TP worker checks.\n"
    "            c.connector_worker = None\n"
    "            del w\n"
    "            gc.collect()\n"
    "            c._nvsnap_state = 'released'\n"
    "        return 1\n"
    "\n"
    "    # NCCL's files through libnvsnap_ibv, however many devices; None when the\n"
    "    # library cannot list them (it lost proof of one once).\n"
    "    def nccl_fds():\n"
    "        import ctypes\n"
    "        try:\n"
    "            f = ctypes.CDLL('libnvsnap_ibv.so', mode=os.RTLD_NOLOAD).nvsnap_ibv_fds\n"
    "        except (OSError, AttributeError):\n"
    "            return []\n"
    "        size = 64\n"
    "        for _ in range(4):\n"
    "            a = (ctypes.c_int * size)()\n"
    "            k = f(a, size)\n"
    "            if k < 0:\n"
    "                return None\n"
    "            if k <= size:\n"
    "                return list(a[:k])\n"
    "            size = k + 8\n"
    "        return None\n"
    "\n"
    "    def w_listed(_w):\n"
    "        return nccl_fds() is not None\n"
    "\n"
    "    def w_rdma(_w, skip=True):\n"
    "        # As rdma_files: NCCL's own, through libnvsnap_ibv, are left to\n"
    "        # \"release\", which closes them.\n"
    "        d, own, devs, n, m = '" GPUSHARE_RDMA_DIR "', set(), set(), 0, 0\n"
    "        first = nccl_fds() if skip else []\n"
    "        own = set(first or [])\n"
    "        for f in os.listdir('/proc/self/fd'):\n"
    "            try:\n"
    "                t = os.readlink('/proc/self/fd/' + f)\n"
    "            except OSError:\n"
    "                continue\n"
    "            if t.startswith(d) or t == '" GPUSHARE_RDMA_EVENT "':\n"
    "                if int(f) not in own:\n"
    "                    n += 1\n"
    "                elif t.startswith(d):\n"
    "                    devs.add(t)\n"
    "        with open('/proc/self/maps') as fm:\n"
    "            for l in fm:\n"
    "                i = l.find(' ' + d)\n"
    "                m += i >= 0 and l[i + 1:].rstrip('\\n') not in devs\n"
    "        # NCCL opened or closed a device meanwhile: count them all.\n"
    "        if own and nccl_fds() != first:\n"
    "            return w_rdma(_w, False)\n"
    "        return os.getpid(), n, m\n"
    "\n"
    "    def w_released(_w):\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        return getattr(get_kv_transfer_group(), '_nvsnap_state', None) == 'released'\n"
    "\n"
    "    def w_resume(_w, engine_id):\n"
    "        from vllm.distributed.kv_transfer import get_kv_transfer_group\n"
    "        c = get_kv_transfer_group()\n"
    "        if c.connector_worker is not None:  # never released: release it, so all match\n"
    "            w_release(_w)\n"
    "        c.kv_transfer_config.engine_id = c.engine_id = engine_id\n"
    "        w = c._nvsnap_cls(c._vllm_config, engine_id, c.kv_cache_config)\n"
    "        w.register_kv_caches(c._nvsnap_kv)\n"
    "        c.connector_worker = w\n"
    "        del c._nvsnap_kv, c._nvsnap_cls\n"
    "        c._nvsnap_state = 'up'\n"
    "        return 1\n"
    "\n"
    "    def engine():\n"
    "        core = sys.modules.get('vllm.v1.engine.core')\n"
    "        f = sys._current_frames().get(threading.main_thread().ident)\n"
    "        while core is not None and f is not None:\n"
    "            if isinstance(f.f_locals.get('self'), core.EngineCoreProc):\n"
    "                return f.f_locals['self']\n"
    "            f = f.f_back\n"
    "        return None\n"
    "\n"
    "    # fn runs on the engine's main thread, at its next idle point. The\n"
    "    # deadline is for the engine to get there: a call it has started\n"
    "    # (claimed) runs to its end and is waited for, so nothing it does\n"
    "    # (a release RPC) runs after this reports failure, and a rollback\n"
    "    # queued next starts after it.\n"
    "    def on_main(e, fn, timeout):\n"
    "        from vllm.v1.engine import EngineCoreRequestType\n"
    "        deadline = time.monotonic() + timeout\n"
    "        while True:\n"
    "            box, lock, st = queue.Queue(), threading.Lock(), ['queued']\n"
    "\n"
    "            def cb(_e=None):\n"
    "                with lock:\n"
    "                    if st[0] != 'queued':\n"
    "                        return\n"
    "                    st[0] = 'claimed'\n"
    "                try:\n"
    "                    box.put(fn(e))\n"
    "                except BaseException as x:\n"
    "                    box.put((True, x))\n"
    "            e._idle_state_callbacks.append(cb)\n"
    "            e.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))\n"
    "            try:\n"
    "                done, res = box.get(timeout=max(0.1, deadline - time.monotonic()))\n"
    "            except queue.Empty:\n"
    "                with lock:\n"
    "                    claimed = st[0] == 'claimed'\n"
    "                    if not claimed:\n"
    "                        st[0] = 'cancelled'\n"
    "                if not claimed:\n"
    "                    raise TimeoutError('the engine did not go idle in %d s' % timeout)\n"
    "                done, res = box.get()\n"
    "            if isinstance(res, BaseException):\n"
    "                raise res\n"
    "            if done:\n"
    "                return res\n"
    "            if time.monotonic() > deadline:\n"
    "                raise TimeoutError('KV transfers still in flight after %d s: %r' % (timeout, res))\n"
    "            time.sleep(0.2)\n"
    "\n"
    "    def stop_listener(s):\n"
    "        t = s._nixl_handshake_listener_t\n"
    "        if t is not None:\n"
    "            s._stop_event.set()\n"
    "            t.join(5)\n"
    "            if t.is_alive():\n"
    "                raise RuntimeError('the NIXL handshake listener did not stop in 5 s')\n"
    "            s._stop_event = threading.Event()\n"
    "            s._nixl_handshake_listener_t = None\n"
    "\n"
    "    def e_resume(e):\n"
    "        from vllm.v1.engine import EngineCoreRequestType\n"
    "        from vllm.v1.request import RequestStatus\n"
    "        st = e.__dict__.get('_nvsnap_nixl')  # dropped only once resumed: a failure can be retried\n"
    "        if st is None:\n"
    "            return True, 'not paused'\n"
    "        kc = e.scheduler.get_kv_connector()\n"
    "        s = kc.connector_scheduler\n"
    "        new_id = None\n"
    "        if any(e.model_executor.collective_rpc(w_released)):\n"
    "            new_id = str(uuid.uuid4())\n"
    "            e.model_executor.collective_rpc(w_resume, args=(new_id,))\n"
    "            e.vllm_config.kv_transfer_config.engine_id = kc.engine_id = s.engine_id = new_id\n"
    "        if host:\n"
    "            s.side_channel_host = os.environ['VLLM_NIXL_SIDE_CHANNEL_HOST'] = host\n"
    "        if new_id or host or s._nixl_handshake_listener_t is None:\n"
    "            stop_listener(s)\n"
    "            meta = {}\n"
    "            for d in e.model_executor.get_kv_connector_handshake_metadata():\n"
    "                meta.update(d or {})\n"
    "            kc.set_xfer_handshake_metadata_pp_aware(meta)\n"
    "        # Wall-clock time: the monotonic clock does not carry across a restore.\n"
    "        n = 0\n"
    "        if time.time() - st['at'] > s._kv_lease_duration / 3:\n"
    "            for r in list(e.scheduler.requests.values()):\n"
    "                p = r.kv_transfer_params\n"
    "                if r.status == RequestStatus.WAITING and p and p.get('do_remote_prefill'):\n"
    "                    p['do_remote_prefill'] = False\n"
    "                    n += 1\n"
    "        e.scheduler.set_pause_state(st['prev'])\n"
    "        del e._nvsnap_nixl\n"
    "        e.input_queue.put_nowait((EngineCoreRequestType.WAKEUP, None))\n"
    "        return True, ('resumed as engine %s, side channel %s:%s, %d request(s) prefilled here'\n"
    "                      % (new_id or kc.engine_id, s.side_channel_host, s.side_channel_port, n))\n"
    "\n"
    "    # Restored into another pod, only UCX 1.21 to 1.23 read their routes again (see\n"
    "    # ucs_netlink_route_exists in gpushare.c): refuse the pause for another.\n"
    "    def ucx_ok():\n"
    "        if op == 'pause' and ucx and not ucx.startswith(('1.21.', '1.22.', '1.23.')):\n"
    "            raise RuntimeError('UCX %s is not 1.21, 1.22 or 1.23: restored into another pod, it would keep the old '\n"
    "                               'pod\\'s routes, and NIXL would reach no peer' % ucx)\n"
    "        return ', UCX ' + ucx if op == 'pause' and ucx else ''\n"
    "\n"
    "    def run():\n"
    "        e = engine()\n"
    "        if e is None:\n"
    "            c = conn()\n"
    "            if c is None:\n"
    "                return 'ok no NIXL KV connector'\n"
    "            v = ucx_ok()\n"
    "            pause = op == 'pause'\n"
    "            deadline = time.monotonic() + 90\n"
    "            while (getattr(c, '_nvsnap_state', None) == 'released') != pause:\n"
    "                if time.monotonic() > deadline:\n"
    "                    raise TimeoutError('the engine did not %s this worker\\'s NIXL connector'\n"
    "                                       % ('release' if pause else 're-create'))\n"
    "                time.sleep(0.2)\n"
    "            return 'ok TP worker: NIXL connector %s%s' % ('released' if pause else 'up', v)\n"
    "        kc = e.scheduler.get_kv_connector()\n"
    "        m = sys.modules.get('vllm.distributed.kv_transfer.kv_connector.v1.nixl.connector')\n"
    "        if kc is None or m is None or not isinstance(kc, m.NixlBaseConnector):\n"
    "            return 'ok no NIXL KV connector'\n"
    "        if not isinstance(kc, m.NixlPullConnector):\n"
    "            raise RuntimeError('%s is not handled, only NixlPullConnector' % type(kc).__name__)\n"
    "        v = ucx_ok()\n"
    "        if op == 'resume':\n"
    "            return 'ok ' + on_main(e, e_resume, 60)\n"
    "        st = e.__dict__.get('_nvsnap_nixl')\n"
    "        if st is not None and st.get('paused'):\n"
    "            return 'ok already paused'\n"
    "        if st is not None:  # a failed pause whose rollback failed too: resume reconciles it\n"
    "            raise RuntimeError('an earlier nixl pause did not finish and was not rolled back: '\n"
    "                               'nixl resume first')\n"
    "        from vllm.v1.core.sched.interface import PauseState\n"
    "        prev = e.scheduler.pause_state\n"
    "        e._nvsnap_nixl = {'prev': prev, 'at': time.time()}\n"
    "        if prev == PauseState.UNPAUSED:\n"
    "            e.scheduler.set_pause_state(PauseState.PAUSED_NEW)\n"
    "\n"
    "        def step(e):\n"
    "            # The check after the release needs NCCL's files listed: without\n"
    "            # the list, refuse before anything stops (the engine id stays).\n"
    "            if not all(e.model_executor.collective_rpc(w_listed)):\n"
    "                raise RuntimeError('fd-identity-unavailable: NCCL\\'s RDMA files cannot be listed in a '\n"
    "                                   'worker: nothing released')\n"
    "            busy = e.model_executor.collective_rpc(w_busy)\n"
    "            if any(busy):\n"
    "                return False, busy\n"
    "            stop_listener(e.scheduler.get_kv_connector().connector_scheduler)\n"
    "            e._nvsnap_nixl['released'] = True\n"
    "            n = sum(e.model_executor.collective_rpc(w_release))\n"
    "            # RDMA left in any worker (but NCCL's, see w_rdma) would fail\n"
    "            # the dump: fail here, so the engine resumes itself.\n"
    "            left = [r for r in e.model_executor.collective_rpc(w_rdma) if r[1] or r[2]]\n"
    "            if left:\n"
    "                raise RuntimeError('RDMA device files still open after the release (pid, open, '\n"
    "                                   'mapped): %s' % left)\n"
    "            e._nvsnap_nixl['paused'] = True  # every worker released and checked\n"
    "            return True, n\n"
    "        try:\n"
    "            n = on_main(e, step, 60)\n"
    "        except BaseException:\n"
    "            try:\n"
    "                on_main(e, e_resume, 30)\n"
    "            except BaseException:\n"
    "                st = e.__dict__.get('_nvsnap_nixl')\n"
    "                if st and not st.get('released'):  # nothing released: just unpause\n"
    "                    del e._nvsnap_nixl\n"
    "                    e.scheduler.set_pause_state(st['prev'])\n"
    "            raise\n"
    "        return 'ok engine paused, NIXL connector released on %d worker(s)%s' % (n, v)\n"
    "\n"
    "    try:\n"
    "        rep = run()\n"
    "    except BaseException as x:\n"
    "        rep = 'err %s: %s' % (type(x).__name__, x)\n"
    "    os.write(fd, rep.encode()[:300])\n";

/* A reply's longest form ("ok remapped ...", do_remap) fits: the tool
 * reads at most GPUSHARE_REPLY_MAX bytes of it (nvsnap-gpu-suspend.c). */
static void serve(int s)
{
    char buf[256], rep[GPUSHARE_REPLY_MAX] = "";  /* "live" replies on the socket and leaves rep unset */
    int fd = -1;
    if (msg_recv(s, buf, sizeof(buf), &fd) < 0) return;
    if (!strcmp(buf, "quiesce")) { do_quiesce(rep, sizeof(rep)); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "hold")) {
        do_hold(rep, sizeof(rep));
        if (!strcmp(rep, "ok held")) lease_or_open(s, rep, sizeof(rep), 0);
        msg_send(s, rep, -1);
    }
    else if (!strcmp(buf, "poll")) { do_poll(rep, sizeof(rep), 0); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "plan")) { do_plan(rep, sizeof(rep)); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "tids")) { do_tids(rep, sizeof(rep)); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "step")) { do_poll(rep, sizeof(rep), 1); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "release")) { do_release(rep, sizeof(rep), NULL); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "void") || !strncmp(buf, "void ", 5)) {
        do_void(rep, sizeof(rep), buf[4] ? buf + 5 : NULL);
        msg_send(s, rep, -1);
    }
    else if (!strncmp(buf, "release ", 8)) { do_release(rep, sizeof(rep), buf + 8); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "numa ", 5)) { do_numa(rep, sizeof(rep), buf + 5); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "gpubus ", 7)) { do_gpubus(rep, sizeof(rep), buf + 7); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "load")) { do_load(rep, sizeof(rep), NULL); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "load ", 5)) { do_load(rep, sizeof(rep), buf + 5); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "remap")) { do_remap(rep, sizeof(rep), NULL); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "remap ", 6)) { do_remap(rep, sizeof(rep), buf + 6); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "fabmap ", 7)) { do_fabmap(rep, sizeof(rep), buf + 7); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "touch ", 6)) { do_touch(rep, sizeof(rep), buf + 6); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "resume")) { do_resume(rep, sizeof(rep), 0); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "ucx")) { snprintf(rep, sizeof(rep), "ok ucx %d", nvsnap_ucx_in_use()); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "resume hold")) { do_resume(rep, sizeof(rep), 1); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "resume hold lease")) {
        /* The lease first: the sender's death after the reply still opens. */
        do_resume(rep, sizeof(rep), 1);
        if (!strncmp(rep, "ok", 2)) lease_or_open(s, rep, sizeof(rep), 1);
        msg_send(s, rep, -1);
    }
    else if (!strcmp(buf, "open")) { do_open(rep, sizeof(rep)); msg_send(s, rep, -1); }
    else if (!strcmp(buf, "lease")) {
        snprintf(rep, sizeof(rep), "ok leased");
        lease_or_open(s, rep, sizeof(rep), 0);
        msg_send(s, rep, -1);
    }
    else if (!strcmp(buf, "ibv")) { snprintf(rep, sizeof(rep), "ok ibv %d", ibv_devices()); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "mx ", 3)) { do_py(rep, sizeof(rep), mx_py, sizeof(mx_py), "mx", buf + 3, ""); msg_send(s, rep, -1); }
    else if (!strncmp(buf, "nixl ", 5)) {
        char ucx[32] = ", ''";
        if (ucx_loaded()) snprintf(ucx, sizeof(ucx), ", '%u.%u.%u'", ucx_ver[0], ucx_ver[1], ucx_ver[2]);
        do_py(rep, sizeof(rep), nixl_py, sizeof(nixl_py), "nixl", buf + 5, ucx);
        msg_send(s, rep, -1);
    }
    else if (!strncmp(buf, "export ", 7)) do_export(strtoull(buf + 7, NULL, 10), 0, s);
    else if (!strncmp(buf, "exportfab ", 10)) do_export(strtoull(buf + 10, NULL, 10), 1, s);
    else if (!strcmp(buf, "whose") && fd >= 0) do_whose(fd, s);
    else if (!strncmp(buf, "whosefab ", 9)) do_whosefab(buf + 9, s);
    else if (!strncmp(buf, "ipcget ", 7)) do_ipcget(strtoull(buf + 7, NULL, 10), s);
    else if (!strncmp(buf, "live ", 5)) do_live(strtoull(buf + 5, NULL, 10), s);
    else if (!strncmp(buf, "maps ", 5)) do_maps(buf + 5, s);
    else if (!strncmp(buf, "ids ", 4)) do_ids(buf + 4, s);
    else { snprintf(rep, sizeof(rep), "err unknown command"); msg_send(s, rep, -1); }
    /* "release" ends the lease unless it refused before changing anything
     * (busy state lock, not quiesced, a GIN or RMA context, UCX refused
     * before it destroyed anything, shim_oom with no verbs to suspend, an
     * export it cannot save: release_untouched): reopening the gates over
     * memory that may be partly released could corrupt it. "resume" ends it once it
     * reopened the gates, or ("resume hold") left them for "open"; "open"
     * only once it opened them ("ok not held" opened nothing). If one fails
     * (a busy state lock), the holder's exit still reopens them. "hold",
     * "lease" and "resume hold lease" took their lease above, before
     * answering. */
    if (((!strcmp(buf, "release") || !strncmp(buf, "release ", 8)) && !release_untouched) ||
             (!strncmp(buf, "resume", 6) && strcmp(buf, "resume hold lease") && !strncmp(rep, "ok", 2)) ||
             (!strcmp(buf, "open") && !strcmp(rep, "ok opened"))) {
        lease_end();
        expiry_pid = 0;
    }
    if (fd >= 0) close(fd);
    if (strncmp(buf, "export", 6) && strncmp(buf, "whose", 5) && strncmp(buf, "ipcget", 6) &&
        strcmp(buf, "poll") && strcmp(buf, "step"))
        logf_("%s: %s", buf, rep);
}

/* Our threads block every signal but synchronous faults, which would
 * otherwise kill the process without a trace. */
static __thread int wc_thread;
static struct sigaction old_sa[NSIG];
static const int fault_sigs[] = { SIGSEGV, SIGBUS, SIGILL, SIGFPE, SIGABRT };

static void on_fault(int sig, siginfo_t *si, void *uc)
{
    if (wc_thread) {
        char b[160];
        int n = snprintf(b, sizeof(b), "[nvsnap-gpushare %d] signal %d in a gpushare thread, addr %p\n",
                         getpid(), sig, si->si_addr);
        ssize_t __attribute__((unused)) w = write(2, b, n);
        void *bt[48];
        backtrace_symbols_fd(bt, backtrace(bt, 48), 2);
    }
    /* Re-run the fault under the previous handler (e.g. Python faulthandler). */
    sigaction(sig, &old_sa[sig], NULL);
    (void)uc;
}

static void wc_thread_init(void)
{
    sigset_t m;
    sigfillset(&m);
    for (size_t i = 0; i < sizeof(fault_sigs) / sizeof(fault_sigs[0]); i++) sigdelset(&m, fault_sigs[i]);
    pthread_sigmask(SIG_SETMASK, &m, NULL);
    prctl(PR_SET_NAME, GPUSHARE_THREAD);
    wc_thread = 1;
}

static void install_fault_handler(void)
{
    void *bt[1];
    backtrace(bt, 1);  /* load libgcc now, not in the handler */
    struct sigaction sa = { .sa_sigaction = on_fault, .sa_flags = SA_SIGINFO | SA_NODEFER };
    sigemptyset(&sa.sa_mask);
    for (size_t i = 0; i < sizeof(fault_sigs) / sizeof(fault_sigs[0]); i++)
        sigaction(fault_sigs[i], &sa, &old_sa[fault_sigs[i]]);
}

static int listen_fd = -1;
static pid_t ctl_pid;  /* pid the control thread was started for */

/* The fault handler is installed by the first control thread, never by the
 * thread that starts it: start_ctl may run under mu (mark_untracked), and
 * the handler's first backtrace() loads the unwinder (dlopen: the loader
 * lock), which a constructor waiting for mu may hold. */
static int fault_handler_due;
static void *ctl_main(void *arg)
{
    __atomic_store_n(&ev_ctl_tid, (pid_t)syscall(SYS_gettid), __ATOMIC_SEQ_CST);
    wc_thread_init();
    if (__atomic_exchange_n(&fault_handler_due, 0, __ATOMIC_SEQ_CST)) install_fault_handler();
    ctl_thread = 1;
    /* It never exits: a process has one control thread (ctl_pid), and
     * without it "resume" is never served and held launches never run. A
     * poll or accept that fails (no fd free for the connection: EMFILE,
     * ENFILE; no memory: ENOMEM, ENOBUFS; an aborted connection) is tried
     * again after 10 ms; the tool's request waits in the queue meanwhile. */
    for (;;) {
        struct pollfd p[2] = { { listen_fd, POLLIN, 0 }, { lease_fd, POLLIN, 0 } };
        int r = poll(p, 2, expiry_pid ? 1000 : -1);
        if (r < 0) {
            if (errno != EINTR) usleep(10000);
            continue;
        }
        if (p[1].revents) lease_expired();
        else if (expiry_pid && lease_recover() == 0) logf_("hold: the state lock is free again: launches run");
        if (!p[0].revents) continue;
        int s = accept4(listen_fd, NULL, NULL, SOCK_CLOEXEC);
        if (s < 0) {
            /* A full stderr pipe must not block a queued resume or lease expiry. */
            if (errno != EINTR && errno != ECONNABORTED) usleep(10000);
            continue;
        }
        if (peer_ok(s, 0)) serve(s);
        close(s);
    }
    return arg;
}

/* A fork child's control socket and lease are its parent's: shim_reset
 * forgets them (the fork contract), and the child's first start_ctl makes
 * its own. */
static pthread_mutex_t smu = PTHREAD_MUTEX_INITIALIZER;
static void start_ctl(void)
{
    slock(&smu);
    if (ctl_pid != getpid()) {
        struct sockaddr_un a;
        socklen_t len = sock_addr(getpid(), &a);
        int ls = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
        __atomic_store_n(&listen_fd, ls, __ATOMIC_SEQ_CST);
        pthread_t t;
        static int handled;  /* the fault handler: once per process image */
        if (!handled) handled = 1, __atomic_store_n(&fault_handler_due, 1, __ATOMIC_SEQ_CST);
        char st;
        unsigned long long me = 0;
        if (proc_start(getpid(), &st, &me) != 0) me = 0;
        __atomic_store_n(&self_start, me, __ATOMIC_SEQ_CST);
        __atomic_store_n(&self_start_unread, !me, __ATOMIC_SEQ_CST);  /* before the control thread can serve a "load" */
        __atomic_store_n(&ev_ctl_tid, -1, __ATOMIC_SEQ_CST);
        if (listen_fd >= 0 && bind(listen_fd, (struct sockaddr *)&a, len) == 0 &&
            listen(listen_fd, 16) == 0 && pthread_create(&t, NULL, ctl_main, NULL) == 0) {
            pthread_detach(t);
            ctl_pid = getpid();
        } else {
            int e = errno;
            __atomic_store_n(&ev_ctl_tid, 0, __ATOMIC_SEQ_CST);
            shim_fd_close(&listen_fd);  /* its own, made above: the next use tries again */
            logf_("control socket: %s", strerror(e));
        }
    }
    pthread_mutex_unlock(&smu);
}

/* Ask every process with a control socket whether it exported fd, or
 * (req "whosefab <hex>") a fabric handle. Only processes on this node are
 * asked: memory shared across nodes (multi-node NVLink) is not tracked, so
 * its checkpoint is refused. */
static int find_exporter(const char *req, int fd, unsigned long long *key, int *mc, int *busy)
{
    char line[512], rep[64], name[64];
    int me = getpid(), found = 0;
    if (busy) *busy = 0;
    FILE *fp = fopen("/proc/net/unix", "r");
    if (!fp) return 0;
    while (!found && fgets(line, sizeof(line), fp)) {
        char *p = strstr(line, "@nvsnap-gpushare.");
        int pid;
        unsigned long flags = 0;
        /* Only the listening socket (__SO_ACCEPTCON): a connection to it
         * shows its name too, and a peer that does not accept must cost one
         * timeout, not one per queued connection. */
        if (!p || sscanf(line, "%*s %*x %*x %lx", &flags) != 1 || !(flags & 0x10000)) continue;
        if (sscanf(p + 1, GPUSHARE_SOCK_FMT, &pid) != 1 || pid == me) continue;
        snprintf(name, sizeof(name), GPUSHARE_SOCK_FMT, pid);
        if (strncmp(p + 1, name, strlen(name)) || (p[1 + strlen(name)] != '\n' && p[1 + strlen(name)] != 0))
            continue;
        rep[0] = 0;  /* a failed request leaves it as it was */
        int owner = 0, rq = request_owned(pid, req, fd, rep, sizeof(rep), NULL, &owner);
        char st = 0;
        unsigned long long start;
        if (rq == 0 && !strncmp(rep, "ok ", 3)) {
            char *end;
            *key = strtoull(rep + 3, &end, 10);
            *mc = !strcmp(end, " mc");
            found = pid;
        } else if (busy && rq == 0 && !strncmp(rep, "err busy", 8)) {
            *busy = 1;  /* not "not ours": it could not look */
        } else if (busy && rq < 0 && owner && proc_start(pid, &st, &start) != -1 && st != 'Z' && st != 'X') {
            /* The socket's owner, alive, gave no reply: unsure, not "not
             * ours". A socket another process holds under that pid's name
             * (another pid namespace on this network namespace) is not
             * ours, as before. */
            *busy = 1;
        }
    }
    fclose(fp);
    if (found && busy) *busy = 0;
    return found;
}

/* ── UCX route checks after a restore into another pod ───────────────── */

/* UCX checks that a RoCE device can reach a peer against the routing
 * table, which it reads once per process (ucs_netlink_init_routing_table_cache
 * in UCX 1.22) and never again. A process restored into another pod keeps
 * the old pod's table, in which the new pod's interfaces have no routes, so
 * UCX finds no device that reaches anything (NIXL: NIXL_ERR_BACKEND). UCX's
 * RoCE and TCP transports call the functions below in libucs through the
 * dynamic linker, so they are defined here: while the process is in the
 * network namespace it was in at the first call (when UCX read its table),
 * they call UCX's; in another one, they read the routes again on each call
 * and match them as UCX does: every table (policy rules, as in pods whose
 * RoCE interfaces have their own tables, are ignored), longest prefix on the
 * interface. Only for UCX 1.21, 1.22 and 1.23, whose signatures these are;
 * other versions keep UCX's table. 1.23 replaced ucs_netlink_is_best_route
 * with ucs_netlink_route_matches (a relaxed mode that accepts any route
 * but a default one) and added ucs_netlink_foreach_route; the others are
 * unchanged. */

struct ucx_find { const char *stem; char path[512]; };

static int ucx_find_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ucx_find *f = arg;
    const char *b = strrchr(info->dlpi_name, '/');
    size_t n = strlen(f->stem);
    (void)size;
    b = b ? b + 1 : info->dlpi_name;
    if (strncmp(b, f->stem, n) || (b[n] != '-' && b[n] != '.')) return 0;
    snprintf(f->path, sizeof(f->path), "%s", info->dlpi_name);
    return 1;
}

/* NAME in the loaded UCX library STEM ("libucs", "libucp"; NIXL bundles
 * them as libucs-<hash>.so and loads them RTLD_LOCAL). */
static void *ucx_sym(const char *stem, const char *name)
{
    struct ucx_find f = { stem, "" };
    void *h, *p;
    if (!dl_iterate_phdr(ucx_find_cb, &f) || !(h = dlopen(f.path, RTLD_LAZY | RTLD_NOLOAD))) return NULL;
    p = real_dlsym()(h, name);
    dlclose(h);
    return p;
}

/* 1 with the version of the UCX loaded in this process in ucx_ver; 0 if
 * none is (yet). */
static int ucx_loaded(void)
{
    static int found;
    if (!__atomic_load_n(&found, __ATOMIC_ACQUIRE)) {
        unsigned v[3];
        void (*get)(unsigned *, unsigned *, unsigned *) =
            (void (*)(unsigned *, unsigned *, unsigned *))ucx_sym("libucp", "ucp_get_version");
        if (!get) return 0;
        get(&v[0], &v[1], &v[2]);
        memcpy(ucx_ver, v, sizeof(v));
        __atomic_store_n(&found, 1, __ATOMIC_RELEASE);
    }
    return 1;
}

/* UCX 1.21 to 1.23: ucs_netlink_route_exists is the same in all three
 * (1.22 adds ucs_netlink_get_local_route_ndev_index, which 1.21's
 * transports never call; 1.23 replaces ucs_netlink_is_best_route, see
 * above). */
static int ucx_routes_known(void)
{
    return ucx_loaded() && ucx_ver[0] == 1 && ucx_ver[1] >= 21 && ucx_ver[1] <= 23;
}

static unsigned long first_netns;

/* 1 when the kernel answers: the process was restored, or left the network
 * namespace UCX read its routes in. */
static int kernel_routes(void)
{
    static int said;
    unsigned long want = 0;
    struct stat st;
    int restored = __atomic_load_n(&routes_restored, __ATOMIC_SEQ_CST);
    if (!restored) {
        if (stat("/proc/self/ns/net", &st)) return 0;
        if (__atomic_compare_exchange_n(&first_netns, &want, (unsigned long)st.st_ino, 0, __ATOMIC_SEQ_CST,
                                        __ATOMIC_SEQ_CST) || want == st.st_ino)
            return 0;
    }
    int k = ucx_routes_known();
    const char *why = restored ? "restored" : "network namespace changed";
    if (!__atomic_exchange_n(&said, 1, __ATOMIC_SEQ_CST)) {
        if (k) logf_("%s since UCX read its routes: UCX route checks read the routes again", why);
        else logf_("%s since UCX read its routes, but UCX %u.%u.%u is not 1.21, 1.22 or 1.23: "
                   "UCX keeps the old routes, and RoCE peers may look unreachable", why, ucx_ver[0], ucx_ver[1],
                   ucx_ver[2]);
    }
    return k;
}

struct rt { int oif, type, len, family; unsigned char dst[16]; };

/* The routes of address family FAM in every table, as UCX reads them
 * (RTM_GETROUTE dump; a route without an interface or a destination it
 * needs is left out): each to EACH as it arrives, however many there are.
 * Their count, -1, or RT_DUMP_INTR when the kernel marked the dump
 * interrupted (NLM_F_DUMP_INTR: the tables changed during it, and a route
 * may be missing): what went to EACH is then incomplete. */
#define RT_DUMP_INTR (-2)
static int rt_dump(int fam, void (*each)(const struct rt *, void *), void *arg)
{
    struct { struct nlmsghdr h; struct rtmsg r; } req = {
        { NLMSG_LENGTH(sizeof(struct rtmsg)), RTM_GETROUTE, NLM_F_REQUEST | NLM_F_DUMP, 1, 0 },
        { .rtm_family = (unsigned char)fam } };
    /* On the heap: UCX looks routes up on its threads, whose stack may be
     * only a few KiB. No room: no routes read (-1), as a failed socket. */
    enum { RT_BUF = 16384 };
    char *buf = malloc(RT_BUF);
    struct timeval tv = { 1, 0 };
    if (!buf) return -1;
    int fd = socket(AF_NETLINK, SOCK_RAW | SOCK_CLOEXEC, NETLINK_ROUTE), k = 0, done = 0, intr = 0;
    if (fd < 0) { free(buf); return -1; }
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    if (send(fd, &req, req.h.nlmsg_len, 0) != (ssize_t)req.h.nlmsg_len) done = 1, k = -1;
    while (!done) {
        ssize_t got = recv(fd, buf, RT_BUF, 0);
        int left = (int)got;
        if (got <= 0) { k = -1; break; }
        for (struct nlmsghdr *h = (struct nlmsghdr *)buf; NLMSG_OK(h, left); h = NLMSG_NEXT(h, left)) {
            if (h->nlmsg_flags & NLM_F_DUMP_INTR) intr = 1;
            if (h->nlmsg_type == NLMSG_DONE || h->nlmsg_type == NLMSG_ERROR) {
                if (h->nlmsg_type == NLMSG_ERROR) k = -1;
                done = 1;
                break;
            }
            if (h->nlmsg_type != RTM_NEWROUTE) continue;
            struct rtmsg *m = NLMSG_DATA(h);
            struct rt e = { -1, m->rtm_type, m->rtm_dst_len, m->rtm_family, { 0 } };
            int alen = RTM_PAYLOAD(h), dst = 0;
            for (struct rtattr *x = RTM_RTA(m); RTA_OK(x, alen); x = RTA_NEXT(x, alen)) {
                if (x->rta_type == RTA_OIF && RTA_PAYLOAD(x) >= sizeof(int)) memcpy(&e.oif, RTA_DATA(x), sizeof(int));
                else if (x->rta_type == RTA_DST && RTA_PAYLOAD(x) <= sizeof(e.dst)) {
                    memcpy(e.dst, RTA_DATA(x), RTA_PAYLOAD(x));
                    dst = 1;
                }
            }
            if (e.oif != -1 && (!e.len || dst)) each(&e, arg), k++;
        }
    }
    close(fd);
    free(buf);
    return k >= 0 && intr ? RT_DUMP_INTR : k;
}

struct rt_match { const unsigned char *a; int bits, oif, type, best, dev, all; };

/* Of the routes of type TYPE (any when 0) that hold the address: the
 * longest prefix out of interface OIF (any when < 0) in BEST, its
 * interface in DEV, and the longest out of any interface in ALL. */
static void rt_match(const struct rt *e, void *arg)
{
    struct rt_match *q = arg;
    int full = e->len / 8, rem = e->len % 8;
    if ((q->type && e->type != q->type) || e->len > q->bits || (e->len <= q->best && e->len <= q->all)) return;
    if (memcmp(q->a, e->dst, full) || (rem && ((q->a[full] ^ e->dst[full]) & (0xff << (8 - rem)) & 0xff))) return;
    if (e->len > q->all) q->all = e->len;
    if ((q->oif < 0 || e->oif == q->oif) && e->len > q->best) {
        q->best = e->len;
        q->dev = e->oif;
    }
}

/* The longest prefix among the routes that hold SA, out of interface OIF
 * (any when < 0) and of type TYPE (any when 0); its interface in *DEV, and
 * in *ALL (when not NULL) the longest out of any interface, from the same
 * dump (two dumps could each see different tables). -1 if none, or if
 * every dump was interrupted (read up to 3 times: a partial one could miss
 * the longer prefix and name the wrong interface). */
static int rt_len(const struct sockaddr *sa, int oif, int type, int *dev, int *all)
{
    struct rt_match q = {
        sa->sa_family == AF_INET ? (const unsigned char *)&((const struct sockaddr_in *)sa)->sin_addr
        : sa->sa_family == AF_INET6 ? (const unsigned char *)&((const struct sockaddr_in6 *)sa)->sin6_addr
        : NULL,
        sa->sa_family == AF_INET ? 32 : 128, oif, type, -1, -1, -1 };
    if (all) *all = -1;
    if (!q.a) return -1;
    int k = RT_DUMP_INTR;
    for (int i = 0; i < 3 && k == RT_DUMP_INTR; i++) {
        q.best = q.dev = q.all = -1;
        k = rt_dump(sa->sa_family, rt_match, &q);
    }
    if (k < 0) return -1;
    if (q.best >= 0) *dev = q.dev;
    if (all) *all = q.all;
    return q.best;
}

/* ── UCX's GPU-device API ──────────────────────────────────────────────
 *
 * ucp_device_{local,remote}_mem_list_create hand GPU kernels NIC handles:
 * the GPU posts work to the NIC itself. No release can take those back from
 * kernels that may run, so a process with a list live is refused at
 * "quiesce", with this reason. (Its RDMA files would fail the RDMA check
 * there anyway, but not say why.) vLLM uses the API with
 * --all2all-backend nixl_ep. The lists are counted, not wrapped: a create
 * goes on to the caller's own UCX (NIXL bundles one and loads it
 * RTLD_LOCAL; see ucx_dev_real), and a release to the copy that made the
 * list. Prototypes as in
 * UCX's ucp/api/device/ucp_host.h, with the handle types opaque. */
/* Every loaded libucp that exports name, but this library: how many
 * (up to 2), the first in *one. */
struct ucx_copies { const char *name; void *self, *one; int n; };

static int ucx_copies_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ucx_copies *c = arg;
    const char *b = strrchr(info->dlpi_name, '/');
    void *h, *p;
    (void)size;
    b = b ? b + 1 : info->dlpi_name;
    if (strncmp(b, "libucp", 6) || (b[6] != '-' && b[6] != '.')) return 0;
    if (!(h = dlopen(info->dlpi_name, RTLD_LAZY | RTLD_NOLOAD))) return 0;
    p = real_dlsym()(h, c->name);
    dlclose(h);
    if (p && p != c->self && p != c->one) {
        if (!c->n) c->one = p;
        c->n++;
    }
    return c->n > 1;
}

/* The UCX function name that a call from caller means: in the caller's
 * scope (NIXL's UCX plugin, which loads its own UCX copy RTLD_LOCAL), else
 * the loaded libucp's when only one copy exports it. A tail call shows the
 * plugin's caller instead; with two copies loaded that cannot be told, and
 * no copy is guessed (NULL). */
static void *ucx_dev_real(void *caller, const char *name, void *self)
{
    Dl_info di;
    void *h, *p = NULL;
    if (dladdr(caller, &di) && di.dli_fname && (h = dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD))) {
        p = real_dlsym()(h, name);
        dlclose(h);
    }
    if (p && p != self) return p;
    struct ucx_copies c = { name, self, NULL, 0 };
    dl_iterate_phdr(ucx_copies_cb, &c);
    if (c.n == 1) return c.one;
    if (c.n > 1) logf_("%s: called from outside any UCX copy's scope with %d+ loaded: not guessing which", name, c.n);
    return NULL;
}

/* The release of the UCX copy that defines fn (one of its functions). */
static void *ucx_dev_owner_release(void *fn)
{
    Dl_info di;
    void *h, *p = NULL;
    if (dladdr(fn, &di) && di.dli_fname && (h = dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD))) {
        p = real_dlsym()(h, "ucp_device_mem_list_release");
        dlclose(h);
    }
    return p;
}

/* The lists counted: each handle with the release of the copy that made
 * it, so that its release reaches that copy and only then counts. */
struct ucx_dev_list { void *h; void (*release)(void *); };
VEC(struct ucx_dev_list, ucx_dev_tab);
static pthread_mutex_t ucx_dev_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t ucx_slot_mu = PTHREAD_MUTEX_INITIALIZER;

/* A create counts as live from its start (a "quiesce" that runs meanwhile
 * refuses), and waits while launches are held: a list made after a
 * "quiesce" passed would be live through the checkpoint. Not through the
 * launch gate's own entry, whose "step" permits pace the catch-up. */
static void ucx_dev_enter(void)
{
    for (;;) {
        __atomic_add_fetch(&ucx_dev_live, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&lgate.closed, __ATOMIC_SEQ_CST)) return;
        __atomic_sub_fetch(&ucx_dev_live, 1, __ATOMIC_SEQ_CST);
        pthread_mutex_lock(&gate_mu);
        while (lgate.closed) pthread_cond_wait(&gate_cv, &gate_mu);
        pthread_mutex_unlock(&gate_mu);
    }
}

/* A list made at h by the copy whose release is rel. An entry already at
 * h is stale: two live lists never share an address, so that list was
 * released where this library did not see it (its copy's release reached
 * another way) and h was handed out again, by any copy. It is dropped and
 * stops counting; kept, a release of the new list would reach the old
 * list's copy, and both copies' counts go wrong. */
static void ucx_dev_record(void *h, void (*rel)(void *))
{
    int stale = 0;
    pthread_mutex_lock(&ucx_dev_mu);
    for (int i = 0; i < n_ucx_dev_tab; i++)
        if (ucx_dev_tab[i].h == h) DEL(ucx_dev_tab, i), i--, stale++;
    PUSH(ucx_dev_tab, ((struct ucx_dev_list){ h, rel }));
    pthread_mutex_unlock(&ucx_dev_mu);
    __atomic_add_fetch(&ucx_dev_made, 1, __ATOMIC_SEQ_CST);
    if (stale) {
        __atomic_sub_fetch(&ucx_dev_live, stale, __ATOMIC_SEQ_CST);
        logf_("UCX device memory list %p made again: %d earlier list(s) there were released unseen", h, stale);
    }
}

/* Only from an application call. A UCX-only child must have a control
 * socket on which to refuse quiesce, even when its first call fails. */
static int ucx_child_refused(void)
{
    shim_image();
    if (!ux_inherited) return 0;
    start_ctl();
    return 1;
}

/* ucs_status_t is a packed enum: one byte, UCS_OK 0, UCS_ERR_NO_ELEM -12. */
static int8_t ucx_dev_create(int8_t (*real)(const void *, void *), const void *params, void *mem_list_h)
{
    NOCANCEL;
    if (ucx_child_refused()) return -22;
    if (!real) return -12;
    if (nvsnap_ucx_generation()) return -22; /* UNSUPPORTED: its params hold unmapped handles */
    start_ctl(); /* "quiesce" must reach it to refuse */
    ucx_dev_enter();
    if (nvsnap_ucx_generation()) { /* a rebuild ran while it waited at the gate */
        __atomic_sub_fetch(&ucx_dev_live, 1, __ATOMIC_SEQ_CST);
        return -22;
    }
    int8_t r = real(params, mem_list_h);
    if (r == 0 && mem_list_h) ucx_dev_record(*(void **)mem_list_h, (void (*)(void *))ucx_dev_owner_release((void *)real));
    else __atomic_sub_fetch(&ucx_dev_live, 1, __ATOMIC_SEQ_CST); /* no list: not live */
    return r;
}

#define UCX_DEV_CREATE(fn)                                                                        \
    int8_t fn(const void *params, void *mem_list_h) __attribute__((visibility("default")));       \
    int8_t fn(const void *params, void *mem_list_h)                                               \
    {                                                                                             \
        NOCANCEL;                                                                                 \
        if (ucx_child_refused()) return -22;                                                       \
        return ucx_dev_create((int8_t (*)(const void *, void *))ucx_dev_real(__builtin_return_address(0), #fn, \
                                                                             (void *)fn), params, mem_list_h); \
    }
UCX_DEV_CREATE(ucp_device_local_mem_list_create)
UCX_DEV_CREATE(ucp_device_remote_mem_list_create)

/* A counted list goes to the copy that made it, and stops counting only
 * once that release has returned (a "quiesce" meanwhile refuses). One whose
 * copy is unknown is not passed anywhere: it stays counted, and the capture
 * keeps being refused. Any other goes to dflt (the caller's copy), as
 * without this library. */
static void ucx_dev_release(void (*dflt)(void *), void *mem_list_h)
{
    NOCANCEL;
    if (ucx_child_refused()) return;
    void (*owner)(void *) = NULL;
    int counted = 0;
    pthread_mutex_lock(&ucx_dev_mu);
    for (int i = 0; mem_list_h && !counted && i < n_ucx_dev_tab; i++)
        if (ucx_dev_tab[i].h == mem_list_h) {
            counted = 1, owner = ucx_dev_tab[i].release;
            if (owner) DEL(ucx_dev_tab, i); /* gone before its handle can be reused; still counted */
        }
    pthread_mutex_unlock(&ucx_dev_mu);
    if (counted && !owner) {
        logf_("ucp_device_mem_list_release(%p): the UCX copy that made it is unknown: not released", mem_list_h);
        return;
    }
    if (!counted) owner = dflt;
    if (owner) owner(mem_list_h);
    if (!counted) return;
    __atomic_sub_fetch(&ucx_dev_live, 1, __ATOMIC_SEQ_CST);
}

void ucp_device_mem_list_release(void *mem_list_h) __attribute__((visibility("default")));
void ucp_device_mem_list_release(void *mem_list_h)
{
    NOCANCEL;
    if (ucx_child_refused()) return;
    pthread_mutex_lock(&ucx_dev_mu);
    int known = 0;
    for (int i = 0; mem_list_h && !known && i < n_ucx_dev_tab; i++) known = ucx_dev_tab[i].h == mem_list_h;
    pthread_mutex_unlock(&ucx_dev_mu);
    /* The caller's copy is looked up only for a list this library does not count. */
    ucx_dev_release(known ? NULL : (void (*)(void *))ucx_dev_real(__builtin_return_address(0), "ucp_device_mem_list_release",
                                                                   (void *)ucp_device_mem_list_release), mem_list_h);
}

/* The device API looked up by a plugin in its own UCX copy (dlsym on a
 * handle: NIXL's plugin may, and the call then never reaches the exports
 * above): the calls of one copy, bound to it, so that its lists are
 * counted and its releases drop them. A copy per slot, up to UCX_DEV_SLOTS. */
#define UCX_DEV_SLOTS 8
static struct { void *base; int8_t (*lc)(const void *, void *), (*rc)(const void *, void *); void (*rel)(void *); }
    ucx_dev_slot[UCX_DEV_SLOTS];
#define UCX_DEV_SLOT(n)                                                                                         \
    static int8_t ucx_dev_lc_##n(const void *p, void *h) { return ucx_dev_create(ucx_dev_slot[n].lc, p, h); }    \
    static int8_t ucx_dev_rc_##n(const void *p, void *h) { return ucx_dev_create(ucx_dev_slot[n].rc, p, h); }    \
    static void ucx_dev_rel_##n(void *h) { NOCANCEL; ucx_dev_release(ucx_dev_slot[n].rel, h); }
UCX_DEV_SLOT(0) UCX_DEV_SLOT(1) UCX_DEV_SLOT(2) UCX_DEV_SLOT(3)
UCX_DEV_SLOT(4) UCX_DEV_SLOT(5) UCX_DEV_SLOT(6) UCX_DEV_SLOT(7)
#define UCX_DEV_FNS(n) { (void *)ucx_dev_lc_##n, (void *)ucx_dev_rc_##n, (void *)ucx_dev_rel_##n }
static void *const ucx_dev_fns[UCX_DEV_SLOTS][3] = { UCX_DEV_FNS(0), UCX_DEV_FNS(1), UCX_DEV_FNS(2), UCX_DEV_FNS(3),
                                                    UCX_DEV_FNS(4), UCX_DEV_FNS(5), UCX_DEV_FNS(6), UCX_DEV_FNS(7) };
static int8_t ucx_dev_no_slot(const void *p, void *h) { (void)p; (void)h; return -12; }

/* What dlsym hands out for name (one of the three) found at real. A
 * create with no slot left fails (UCS_ERR_NO_ELEM) rather than make a list
 * no "quiesce" sees; a release then goes to the copy as it is. */
static void *ucx_dev_sym(const char *name, void *real)
{
    NOCANCEL;
    int k = !strcmp(name, "ucp_device_local_mem_list_create") ? 0 :
            !strcmp(name, "ucp_device_remote_mem_list_create") ? 1 :
            !strcmp(name, "ucp_device_mem_list_release") ? 2 : -1;
    Dl_info di;
    if (k < 0 || real == (void *)ucp_device_local_mem_list_create || real == (void *)ucp_device_remote_mem_list_create ||
        real == (void *)ucp_device_mem_list_release)
        return real;
    void *base = dladdr(real, &di) ? di.dli_fbase : real;
    shim_image();
    pthread_mutex_lock(&ucx_slot_mu);
    int n = 0;
    while (n < UCX_DEV_SLOTS && ucx_dev_slot[n].base && ucx_dev_slot[n].base != base) n++;
    if (n < UCX_DEV_SLOTS) {
        ucx_dev_slot[n].base = base;
        if (k == 0) ucx_dev_slot[n].lc = (int8_t (*)(const void *, void *))real;
        else if (k == 1) ucx_dev_slot[n].rc = (int8_t (*)(const void *, void *))real;
        else ucx_dev_slot[n].rel = (void (*)(void *))real;
    }
    pthread_mutex_unlock(&ucx_slot_mu);
    if (n < UCX_DEV_SLOTS) return ucx_dev_fns[n][k];
    logf_("%s: more than %d UCX copies: %s", name, UCX_DEV_SLOTS, k < 2 ? "its lists are refused" : "not counted");
    return k < 2 ? (void *)ucx_dev_no_slot : real;
}

int ucs_netlink_route_exists(int if_index, const struct sockaddr *sa_remote, int *netmask_len_p)
{
    static int (*real)(int, const struct sockaddr *, int *);
    int len, dev;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(int, const struct sockaddr *, int *))ucx_sym("libucs", __func__);
        return real ? real(if_index, sa_remote, netmask_len_p) : 0;
    }
    len = rt_len(sa_remote, if_index, 0, &dev, NULL);
    if (netmask_len_p) *netmask_len_p = len;
    return len > -1;
}

int ucs_netlink_is_best_route(int if_index, const struct sockaddr *sa_remote)
{
    static int (*real)(int, const struct sockaddr *);
    int len, dev;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(int, const struct sockaddr *))ucx_sym("libucs", __func__);
        return real ? real(if_index, sa_remote) : 0;
    }
    int all;
    len = rt_len(sa_remote, if_index, 0, &dev, &all);
    return len > -1 && all == len;
}

/* UCX 1.23: ROUTE_CHECK 1 (UCS_NETLINK_ROUTE_CHECK_RELAXED) accepts any
 * route to SA_REMOTE out of IF_INDEX but a default one; otherwise, and for
 * a default route, only the longest prefix among every interface's. */
int ucs_netlink_route_matches(int if_index, const struct sockaddr *sa_remote, int route_check)
{
    static int (*real)(int, const struct sockaddr *, int);
    int len, dev;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(int, const struct sockaddr *, int))ucx_sym("libucs", __func__);
        return real ? real(if_index, sa_remote, route_check) : 0;
    }
    int all;
    len = rt_len(sa_remote, if_index, 0, &dev, &all);
    if (len < 0) return 0;
    if (route_check == 1 && len > 0) return 1;
    return all == len;
}

struct rt_list { int oif, n, cap; struct rt *v; };

static void rt_keep(const struct rt *e, void *arg)
{
    struct rt_list *l = arg;
    if (e->oif != l->oif || l->n < 0) return;
    if (l->n == l->cap) {
        struct rt *v = realloc(l->v, (size_t)(l->cap ? l->cap * 2 : 16) * sizeof(*v));
        if (!v) { l->n = -1; return; }
        l->v = v, l->cap = l->cap ? l->cap * 2 : 16;
    }
    l->v[l->n++] = *e;
}

/* UCX 1.23: CB for each route out of IF_INDEX, IPv4 then IPv6, from every
 * table: with its destination (the family's zero address for a default
 * route), prefix length and type. Read in full first (up to 3 times, as
 * rt_len): an interrupted or failed dump calls CB for no route. */
void ucs_netlink_foreach_route(int if_index, void (*cb)(const struct sockaddr *, unsigned, uint8_t, void *),
                               void *arg)
{
    static void (*real)(int, void (*)(const struct sockaddr *, unsigned, uint8_t, void *), void *);
    if (!kernel_routes()) {
        if (!real)
            real = (void (*)(int, void (*)(const struct sockaddr *, unsigned, uint8_t, void *), void *))ucx_sym(
                "libucs", __func__);
        if (real) real(if_index, cb, arg);
        return;
    }
    struct rt_list l = { if_index, 0, 0, NULL };
    static const int fams[] = { AF_INET, AF_INET6 };
    for (int f = 0; f < 2 && l.n >= 0; f++) {
        int start = l.n, k = RT_DUMP_INTR;
        for (int i = 0; i < 3 && k == RT_DUMP_INTR; i++) {
            l.n = start;
            k = rt_dump(fams[f], rt_keep, &l);
        }
        if (k < 0) l.n = -1;
    }
    for (int i = 0; i < l.n; i++) {
        struct sockaddr_storage ss;
        memset(&ss, 0, sizeof(ss));
        ss.ss_family = (sa_family_t)l.v[i].family;
        if (l.v[i].family == AF_INET) memcpy(&((struct sockaddr_in *)&ss)->sin_addr, l.v[i].dst, 4);
        else memcpy(&((struct sockaddr_in6 *)&ss)->sin6_addr, l.v[i].dst, 16);
        cb((const struct sockaddr *)&ss, (unsigned)l.v[i].len, (uint8_t)l.v[i].type, arg);
    }
    free(l.v);
}

int ucs_netlink_get_local_route_ndev_index(const struct sockaddr *sa_remote)
{
    static int (*real)(const struct sockaddr *);
    int dev = -1;
    if (!kernel_routes()) {
        if (!real) real = (int (*)(const struct sockaddr *))ucx_sym("libucs", __func__);
        return real ? real(sa_remote) : -1;
    }
    return rt_len(sa_remote, -1, RTN_LOCAL, &dev, NULL) > -1 ? dev : -1;
}

/* ── Wrappers ─────────────────────────────────────────────────────────── */

/* Driver calls under mu. The app-thread wrappers below call these with mu
 * held; none waits for another thread, process or device that needs mu:
 *   - mem_release, cuMemRelease: the driver frees the handle. For a multicast
 *     object whose team request is still with the fabric manager, RM waits
 *     for the fabric manager's answer (_memMulticastFabricDescriptorFree in
 *     open-gpu-kernel-modules: "to mimic a synchronous op"); the fabric
 *     manager needs nothing from this process. It stays under mu because
 *     the table updates before it must be atomic with it: once the driver
 *     frees the handle, its value can go to a new allocation, which those
 *     updates would then hit.
 *   - mem_retain, cuMemRetainAllocationHandle: takes a reference to this
 *     process's own mapping; under mu so that a reference the driver
 *     accepted is recorded before a release of it or the save check
 *     (xd_eligible) runs.
 *   - mem_unmap, cuMemRelease of an allocation "load" re-created (lmap.ours):
 *     this process's own memory, never imported or multicast.
 *   - w_host_alloc, w_host_reg, w_host_unreg, w_free_host:
 *     cuMemHostRegister and cuMemHostUnregister pin and unpin this
 *     process's pages.
 *   - peer_access, cuMemSetAccess: page tables of this process's devices,
 *     for its cuMemAlloc memory and CUDA IPC mappings (never multicast).
 * w_map (cuMemMap), w_mc_add (cuMulticastAddDevice), mc_bind
 * (cuMulticastBind*) and w_mc_unbind (cuMulticastUnbind) call the driver
 * without mu; mem_export, w_import, w_set_access, w_props, w_alloc,
 * w_free, w_ipc_*, w_mem_create and w_mc_create already did.
 *
 * The control thread's commands take mu with a 2 s timeout (lock_ctl) and
 * do call the driver under it, waiting for peers in "remap" (re-imports,
 * multicast joins) and "resume" (multicast binds and maps). They run while
 * the app's launches and memory calls are held at the gates, the peers'
 * part is served by the peers' control threads (requests time out), and the
 * tool sends "remap" to every process before "resume" to any. */

static CUresult mem_export(void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType type,
                           unsigned long long flags)
{
    slock(&mu);
    int mc = find_mc(h);
    h = real_h(h);
    pthread_mutex_unlock(&mu);
    CUresult r = REAL(r_export, "cuMemExportToShareableHandle")(sh, h, type, flags);
    if (r == CUDA_SUCCESS && type == CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR) {
        start_ctl();
        /* Its reference, kept by the keeper (before mu: see kmu). */
        unsigned gen = 0;
        int ue = 0, slot = keep_fd(*(int *)sh, 'e', &gen, &ue);  /* -1: KS_BROKEN, and nothing is kept */
        /* -3: its handoff failed; recorded unkept (slot -1, uerr), and
         * "quiesce" refuses while it lives (refuse_unkept) */
        int uk = slot == -3;
        if (uk) slot = -1;
        CUdeviceptr va = 0;
        slock(&mu);
        if (mc >= 0) {
            /* Ids are per creator: a re-export by an importer stays
             * unregistered, so its importers' checkpoint is refused. */
            int keep = mcs[mc].creator && (slot >= 0 || uk);
            /* No memory: not recorded (untracked: quiesce refuses); its
             * references go below. */
            if (keep && TRY_PUSH(exps, ((struct exp){ .id = mcs[mc].key, .mc = 1, .slot = slot, .gen = gen,
                                                      .uerr = uk ? ue : 0 })))
                keep = 0;
            pthread_mutex_unlock(&mu);
            if (!keep) keep_drop(slot, gen);
            return r;
        }
        for (int i = 0; !va && i < n_lmaps; i++) if (lmaps[i].h == h) va = lmaps[i].va;
        for (int i = 0; !va && i < n_rets; i++) if (rets[i].h == h) va = rets[i].va;
        /* Not mapped yet: registered when it is (w_map). Until then importers
         * find no exporter, and checkpoint is refused. */
        /* No id (out of memory): it keeps its handle, so w_release still finds it. */
        unsigned long long id = va ? xreg_id(va, 0) : 0;
        int keep = slot >= 0 || uk;
        /* No memory: not recorded (untracked: quiesce refuses); its
         * references go after mu. */
        if (keep && TRY_PUSH(exps, ((struct exp){ .id = id, .h = id ? 0 : h, .slot = slot, .gen = gen,
                                                  .agen = id ? 0 : agen_of(h), .uerr = uk ? ue : 0 })))
            keep = 0;
        pthread_mutex_unlock(&mu);
        if (!keep) keep_drop(slot, gen);
    } else if (r == CUDA_SUCCESS && type == CU_MEM_HANDLE_TYPE_FABRIC) {
        start_ctl();
        struct fexp e = { .fh = *(CUmemFabricHandle *)sh };
        if (getenv("NVSNAP_GPUSHARE_DEBUG")) {
            char hx[129];
            hex_encode(e.fh.data, sizeof(e.fh.data), hx);
            logf_("fabric export h=%llu mc=%d %.32s", (unsigned long long)h, mc, hx);
        }
        slock(&mu);
        if (mc >= 0) {
            e.id = mcs[mc].key;
            e.mc = 1;
            if (mcs[mc].creator) PUSH(fexps, e);  /* ids are per creator, as above */
        } else {
            CUdeviceptr va = 0;
            for (int i = 0; !va && i < n_lmaps; i++) if (lmaps[i].h == h) va = lmaps[i].va;
            for (int i = 0; !va && i < n_rets; i++) if (rets[i].h == h) va = rets[i].va;
            if (va) e.id = xreg_id(va, 0);
            if (!e.id) e.h = h, e.agen = agen_of(h);  /* registered when mapped, as above (or no id: out of memory) */
            PUSH(fexps, e);
        }
        pthread_mutex_unlock(&mu);
    }
    return r;
}

/* In the memory gate, as w_map: an export registers the allocation as
 * shared, which can make it eligible after "plan" counted it as not. The
 * control thread's own exports pass (gate_enter). */
static CUresult w_export(void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType type,
                         unsigned long long flags)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = mem_export(sh, h, type, flags);
    gate_exit(&mgate);
    return r;
}

/* Did this process export os (an fd, or a fabric handle)? Returns our pid. */
static int self_export(void *os, int fab, unsigned long long *key, int *mc)
{
    pid_t me = getpid();
    int found = 0;
    slock(&mu);
    for (int i = 0; fab && !found && i < n_fexps; i++)
        if (fexps[i].id && !memcmp(fexps[i].fh.data, ((CUmemFabricHandle *)os)->data, sizeof(fexps[i].fh.data))) {
            *key = fexps[i].id; *mc = fexps[i].mc; found = me;
        }
    for (int i = 0; !fab && !found && i < n_exps; i++) {
        int same = exps[i].id ? exp_same(i, (int)(uintptr_t)os) : 0;
        if (same < 0) break;  /* unproven: not ours (unresolved, refused at quiesce) */
        if (same) { *key = exps[i].id; *mc = exps[i].mc; found = me; }
    }
    pthread_mutex_unlock(&mu);
    return found;
}

static CUresult import_rec(CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType type)
{
    CUresult r = REAL(r_import, "cuMemImportFromShareableHandle")(h, os, type);
    int fab = type == CU_MEM_HANDLE_TYPE_FABRIC;
    if (r != CUDA_SUCCESS || (type != CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR && !fab)) return r;
    start_ctl();
    unsigned long long key = 0;
    int mc = 0, busy = 0, peer = self_export(os, fab, &key, &mc);
    if (peer) {
        /* our own export (NCCL probes IMEX this way) */
    } else if (fab) {
        char req[16 + 2 * sizeof(((CUmemFabricHandle *)0)->data)] = "whosefab ";
        hex_encode(((CUmemFabricHandle *)os)->data, sizeof(((CUmemFabricHandle *)os)->data), req + 9);
        peer = find_exporter(req, -1, &key, &mc, &busy);
        if (getenv("NVSNAP_GPUSHARE_DEBUG")) logf_("fabric import h=%llu peer=%d %.32s", (unsigned long long)*h, peer, req + 9);
    } else {
        peer = find_exporter("whose", (int)(uintptr_t)os, &key, &mc, &busy);
    }
    /* Not found: looked up again at "quiesce" (see struct imp). */
    struct imp im = { .app_h = *h, .cur_h = *h, .peer = peer, .key = key, .fab = fab, .unsure = busy };
    if (!peer && fab) im.fh = *(CUmemFabricHandle *)os;
    if (!peer && !fab) ucopy_keep((int)(uintptr_t)os, &im.uc);  /* before mu (kmu); none in the app's table */
    slock(&mu);
    rtn_new(im.cur_h);  /* a new import: no retain of an earlier one with this value */
    CUmemGenericAllocationHandle v = app_value(*h);
    im.app_h = v;
    int lost = mc ? TRY_PUSH(mcs, ((struct mcobj){ .app_h = v, .cur_h = im.cur_h, .peer = peer, .key = key, .fab = fab }))
                  : TRY_PUSH(imps, im);
    if (lost) ucopy_drop(&im.uc);
    if (lost && v != im.cur_h) {
        /* A value of ours (after a release) means nothing to the driver
         * without its record: undo the import, as an out-of-memory driver
         * would have failed it. */
        pthread_mutex_unlock(&mu);
        REAL(r_release, "cuMemRelease")(im.cur_h);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    *h = v;  /* the driver's own handle when not recorded */
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_export, the driver's import and its record
 * both: an import reaches the driver only with the gate open, and is
 * recorded before the gate can close behind it, so "release" sees every
 * import there is. No keeper handoff (with pidfd_getfd denied, a sender
 * thread that closes its copy of the app's table) starts once "quiesce"
 * closed it: none is left for the freeze to stop and the armed "void" to
 * wait on. The control thread's own imports pass (gate_enter). */
static CUresult w_import(CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType type)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = import_rec(h, os, type);
    gate_exit(&mgate);
    return r;
}

/* cuMemMap of a multicast object waits in the driver until every device
 * has joined the object (libcuda polls NV00FD_CTRL_CMD_GET_INFO, which
 * answers NV_ERR_NOT_READY until then). A device joins once its rank has
 * the object; with NCCL's symmetric memory, a late rank gets it from this
 * process's proxy thread (cuMemExportToShareableHandle: w_export, which
 * needs mu). So the map runs without mu, in the memory gate (see
 * "Locking"); struct pend says what other threads do meanwhile. */
/* The app's cuMemMap, cuMemUnmap and cuMemRetainAllocationHandle wait in
 * the memory gate, as its allocations do (see w_alloc): each can change
 * which of its allocations "release" may save and free (xd_eligible). A
 * second mapping of a handle, an unmap that keeps the handle, or a retained
 * handle would leave memory "plan" counted as freed in place, after the
 * nodes voted on that plan. The gate is entered before mu, never with it
 * held; the shim's own calls use REAL and never wait here. */
static CUresult w_map(CUdeviceptr va, size_t size, size_t off, CUmemGenericAllocationHandle h,
                      unsigned long long flags)
{
    NOCANCEL;
    CUmemGenericAllocationHandle app = h;
    gate_enter(&mgate);
    __typeof__(r_map) map = REAL(r_map, "cuMemMap");  /* before mu, as mem_release */
    slock(&mu);
    vop_begin(va, size);
    int i = find_imp(h), m = i < 0 ? find_mc(h) : -1, local = i < 0 && m < 0;
    if (i >= 0) h = imps[i].cur_h;
    if (m >= 0) h = mcs[m].cur_h;
    if (local) h = own_h(h);
    unsigned long long id = next_pend++;
    unsigned long long agen = local ? agen_of(h) : 0;
    (void)TRY_PUSH(pends, ((struct pend){ id, app, h, i, m, 0, 0, agen }));  /* lost: see pend_take */
    pthread_mutex_unlock(&mu);
    CUresult r = map ? map(va, size, off, h, flags) : CUDA_ERROR_NOT_FOUND;
    slock(&mu);
    int app_rel;
    unsigned long long pagen;
    if (pend_take(id, &app_rel, &pagen)) agen = pagen;
    if (i >= 0 && (i = imp_at(i, app, h)) < 0)
        m = mc_at(-1, app, h);  /* a join took it for a multicast object meanwhile (imp_to_mc) */
    else if (m >= 0)
        m = mc_at(m, app, h);
    struct exp *drop = NULL;  /* forgotten exports: the keeper drops them after mu (see kmu) */
    int nd = 0;
    if (r == CUDA_SUCCESS) {
        if (!local && i < 0 && m < 0) entry_gone("mapping", app);
        if (i >= 0) PUSH(maps, ((struct map){ .va = va, .size = size, .offset = off, .imp = i }));
        else if (m >= 0) PUSH(mcmaps, ((struct map){ .va = va, .size = size, .offset = off, .imp = m }));
        else if (local) {
            /* Released while this map was in the driver (app_rel), or as
             * another mapping of h says. */
            int rel = app_rel;
            for (int j = 0; j < n_lmaps; j++) if (lmaps[j].h == h) rel |= lmaps[j].app_rel;
            PUSH(lmaps, ((struct lmap){ .va = va, .size = size, .h = h, .off = off, .app_rel = rel, .host = host_marked(h) }));
            rtn_moved(h);
            /* rel exports are of the allocation this map saw released. No id
             * (out of memory): the entry keeps its handle, as before the map. */
            for (int j = 0; j < n_exps; j++)
                if (exps[j].h == h && !exps[j].id && exps[j].rel == app_rel && exps[j].agen == agen &&
                    (exps[j].id = xreg_id(va, 0)))
                    exps[j].h = 0, exps[j].rel = 0, exps[j].agen = 0;
            for (int j = 0; j < n_fexps; j++)
                if (fexps[j].h == h && !fexps[j].id && fexps[j].rel == app_rel && fexps[j].agen == agen &&
                    (fexps[j].id = xreg_id(va, 0)))
                    fexps[j].h = 0, fexps[j].rel = 0, fexps[j].agen = 0;
        }
    } else if (app_rel && !released_pending(h, agen)) {
        /* Released while this map was in the driver, and now never mapped:
         * what w_release left for the map (see struct pend). */
        drop = n_exps ? malloc(n_exps * sizeof(*drop)) : NULL;
        for (int j = n_exps - 1; j >= 0; j--)
            if (exps[j].rel && !exps[j].id && exps[j].h == h && exps[j].agen == agen) {
                if (exps[j].slot >= 0 && drop) drop[nd++] = exps[j];  /* no memory: the keeper holds it until "void" */
                DEL(exps, j);
            }
        for (int j = n_fexps - 1; j >= 0; j--)
            if (fexps[j].rel && !fexps[j].id && fexps[j].h == h && fexps[j].agen == agen) DEL(fexps, j);
    } else if (i >= 0 && !imp_live(i)) {
        /* The app released the import while this map was in the driver
         * (w_release kept it for the map), and nothing else uses it now. */
        imps_forget();
    }
    if (r != CUDA_SUCCESS) mc_drop_unused(m);
    vop_end(va, size);
    pthread_mutex_unlock(&mu);
    for (int j = 0; j < nd; j++) keep_drop(drop[j].slot, drop[j].gen);
    free(drop);
    gate_exit(&mgate);
    if (r == CUDA_SUCCESS && local) start_ctl();  /* "release" must save it (xdrop) */
    return r;
}

/* Drop imports no longer live (imp_live; imps_forget ran first, so their
 * fd is dropped) (mu held). Imports are referenced by index from maps and
 * pends, so only trailing ones go. */
static void imps_trim(void)
{
    while (n_imps && !imp_live(n_imps - 1)) {
        ucopy_drop(&imps[n_imps - 1].uc);
        n_imps--;
    }
}

static CUresult mem_unmap(CUdeviceptr va, size_t size)
{
    NOCANCEL;
    __typeof__(r_release) rel = REAL(r_release, "cuMemRelease");  /* before mu, as mem_release */
    slock(&mu);
    vop_begin(va, size);
    pthread_mutex_unlock(&mu);
    CUresult r = REAL(r_unmap, "cuMemUnmap")(va, size);
    slock(&mu);
    if (r != CUDA_SUCCESS) {
        vop_end(va, size);
        pthread_mutex_unlock(&mu);
        return r;
    }
    for (int i = n_maps - 1; i >= 0; i--)
        if (maps[i].va >= va && maps[i].va < va + size) DEL(maps, i);
    for (int i = n_mcmaps - 1; i >= 0; i--)
        if (mcmaps[i].va >= va && mcmaps[i].va < va + size) {
            int m = mcmaps[i].imp;
            DEL(mcmaps, i);
            mc_drop_unused(m);
        }
    for (int i = n_lmaps - 1; i >= 0; i--)
        if (lmaps[i].va >= va && lmaps[i].va < va + size) {
            if (lmaps[i].ours && rel) rel(lmaps[i].h);
            rtn_moved(lmaps[i].h);
            /* An id names its allocation, never an address (invariant 9),
             * and is never moved: see struct xreg. Released by the app
             * already, the allocation goes with its last mapping
             * (xreg_dead): another mapping of it keeps it, and its id. */
            for (int x = n_xregs - 1; x >= 0; x--)
                if (xregs[x].va == lmaps[i].va && !xregs[x].h) xregs[x].va = 0, xregs[x].changed = lmaps[i].h, xanys_dirty();
            int other = 0;
            for (int j = 0; j < n_lmaps; j++) other |= j != i && lmaps[j].h == lmaps[i].h;
            if (lmaps[i].app_rel && !other) xreg_dead(lmaps[i].h);
            DEL(lmaps, i);
        }
    for (int i = n_rets - 1; i >= 0; i--)
        if (rets[i].va >= va && rets[i].va < va + size) DEL(rets, i);
    xreg_kill(va, size);
    imps_forget();
    imps_trim();
    vop_end(va, size);
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_map. */
static CUresult w_unmap(CUdeviceptr va, size_t size)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = mem_unmap(va, size);
    gate_exit(&mgate);
    return r;
}

static CUresult mem_release(CUmemGenericAllocationHandle h)
{
    /* Resolved before mu: a first lookup may dlopen libcuda (the loader
     * lock), and a thread in a constructor holding that lock may wait for
     * mu. */
    __typeof__(r_release) rel = REAL(r_release, "cuMemRelease");
    slock(&mu);
    /* What the release changes is recorded only once the driver took it: a
     * refused release leaves every record as it was, so a retry is
     * translated and paired the same way (a reserved app value never
     * reaches the driver as itself). */
    int i = find_imp(h), m = i < 0 ? find_mc(h) : -1, sw = -1;
    CUmemGenericAllocationHandle app_h = h;
    if (i >= 0) h = imps[i].cur_h;
    if (m >= 0) h = mcs[m].cur_h;
    for (int j = 0; i < 0 && m < 0 && j < n_swaps && sw < 0; j++)  /* as own_h */
        if (swaps[j].app_h == app_h) sw = j, h = swaps[j].cur_h;
    /* The release of an open retain (of its own memory or at an import's
     * address): the app's own reference stays. */
    struct rtn *t = m < 0 ? rtn_of(h) : NULL;
    int paired = t && t->open;
    /* The HOST mark stays (see hostcs): this may be one of several
     * references (cuMemRetainAllocationHandle), and they are not counted. */
    CUresult r = rel ? rel(h) : CUDA_ERROR_NOT_FOUND;
    if (r != CUDA_SUCCESS) {
        pthread_mutex_unlock(&mu);
        return r;
    }
    if (i >= 0 && !paired) imps[i].app_released = 1;
    if (m >= 0) {
        mcs[m].app_released = 1;
        mc_drop_unused(m);
    }
    if (sw >= 0) DEL(swaps, sw);
    if (paired) t->open = 0;
    for (int j = 0; !paired && i < 0 && m < 0 && j < n_mcbinds; j++)
        if (mcbinds[j].memh == h) mcbinds[j].memh_released = 1;
    /* Not paired: the app's own reference. Its value may stand for a
     * handle "load" re-created (ours, see swaps): then this release took
     * the shim's reference, and neither the unmap nor the next "release"
     * may release it again. */
    for (int j = 0; !paired && i < 0 && m < 0 && j < n_lmaps; j++)
        if (lmaps[j].h == h) lmaps[j].app_rel = 1, lmaps[j].ours = 0;
    /* Another mapping of h (or one in the driver) keeps the allocation,
     * and its id: it dies with the last unmap instead (w_unmap). */
    int mapped = 0;
    for (int j = 0; j < n_lmaps; j++) mapped |= lmaps[j].h == h;
    for (int k = 0; k < n_pends; k++) mapped |= !pends[k].bind && pends[k].app_h == h;
    if (!paired && i < 0 && m < 0 && !mapped) xreg_dead(h);
    imps_forget();  /* an import's own release, or of a retain of it */
    /* A bind of it in the driver records its mcbind later, released. */
    for (int k = 0; !paired && i < 0 && m < 0 && k < n_pends; k++)
        if (pends[k].bind && pends[k].h == h) pends[k].app_rel = 1;
    /* A map of it in the driver records its lmap later (see struct pend). */
    int pending = 0;
    for (int k = 0; !paired && i < 0 && m < 0 && k < n_pends; k++)
        if (pends[k].imp < 0 && pends[k].mc < 0 && !pends[k].bind && pends[k].h == h) pending = pends[k].app_rel = 1;
    /* Exported, never mapped: forget it before the handle value is reused;
     * unless a map is in the driver, which gives it its id or forgets it.
     * Its reference is the keeper's to close (after mu: see kmu). */
    struct exp *drop = n_exps ? malloc(n_exps * sizeof(*drop)) : NULL;
    int nd = 0;
    for (int j = n_exps - 1; !paired && i < 0 && m < 0 && j >= 0; j--)
        if (!exps[j].id && exps[j].h == h) {
            if (pending) { exps[j].rel = 1; continue; }
            if (exps[j].slot >= 0 && drop) drop[nd++] = exps[j];  /* no memory: the keeper holds it until "void" */
            DEL(exps, j);
        }
    for (int j = n_fexps - 1; !paired && i < 0 && m < 0 && j >= 0; j--)
        if (!fexps[j].id && fexps[j].h == h) {
            if (pending) fexps[j].rel = 1;
            else DEL(fexps, j);
        }
    pthread_mutex_unlock(&mu);
    for (int j = 0; j < nd; j++) keep_drop(drop[j].slot, drop[j].gen);
    free(drop);
    return r;
}

/* In the memory gate, as w_map: the release of an open retain can make an
 * allocation "plan" left out eligible, and "release" would copy it. */
static CUresult w_release(CUmemGenericAllocationHandle h)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = mem_release(h);
    gate_exit(&mgate);
    return r;
}

/* cuMemSetAccess changes the access of the locations it names and keeps
 * the others': merge, so that remap grants all of them again. */
static void acc_merge(struct map *m, const CUmemAccessDesc *d, size_t n)
{
    for (size_t k = 0; k < n; k++) {
        int j = 0;
        while (j < m->nacc && (m->acc[j].location.type != d[k].location.type ||
                               m->acc[j].location.id != d[k].location.id)) j++;
        if (d[k].flags == CU_MEM_ACCESS_FLAGS_PROT_NONE) {
            if (j < m->nacc) m->acc[j] = m->acc[--m->nacc];
        } else if (j < m->nacc) {
            m->acc[j] = d[k];
        } else if (m->nacc < MAX_ACC) {
            m->acc[m->nacc++] = d[k];
        } else {
            logf_("access for %#llx: more than %d locations, not all restored", (unsigned long long)m->va, MAX_ACC);
        }
    }
}

/* In the memory gate, driver call and bookkeeping: "quiesce" checks that
 * the owning GPU has access to what "release" copies (owner_access), and
 * an access the app takes away after that would leave the copy reading
 * memory it cannot. The shim's own access changes (remap, load) call the
 * driver directly and are not held. The driver call runs under mu, with
 * its bookkeeping: two app threads' changes then land in the driver and
 * in acc in the same order, so "remap" replays the driver's last one. */
static CUresult w_set_access(CUdeviceptr va, size_t size, const CUmemAccessDesc *d, size_t n)
{
    NOCANCEL;
    __typeof__(r_set_access) set = REAL(r_set_access, "cuMemSetAccess");  /* before mu, as mem_retain */
    gate_enter(&mgate);
    slock(&mu);
    /* After any overlapping map in the driver has recorded itself (vops):
     * otherwise the access lands on a mapping not recorded yet, and a
     * restore maps it without the access the app set. */
    vop_begin(va, size);
    CUresult r = set ? set(va, size, d, n) : CUDA_ERROR_NOT_FOUND;
    if (r == CUDA_SUCCESS) {
        for (int i = 0; i < n_maps; i++)
            if (maps[i].va >= va && maps[i].va < va + size) acc_merge(&maps[i], d, n);
        for (int i = 0; i < n_mcmaps; i++)
            if (mcmaps[i].va >= va && mcmaps[i].va < va + size) acc_merge(&mcmaps[i], d, n);
    }
    vop_end(va, size);
    pthread_mutex_unlock(&mu);
    gate_exit(&mgate);
    return r;
}

static __typeof__(&cuMemRetainAllocationHandle) r_retain;

/* Remember which VA a retained handle came from (see do_export). */
static CUresult mem_retain(CUmemGenericAllocationHandle *h, void *addr)
{
    /* The driver call runs under mu, as w_release's: a reference the
     * driver has accepted is recorded before a release of the same handle
     * or the save check (xd_eligible) can run. */
    __typeof__(r_retain) ret = REAL(r_retain, "cuMemRetainAllocationHandle");  /* before mu, as mem_release */
    slock(&mu);
    CUresult r = ret ? ret(h, addr) : CUDA_ERROR_NOT_FOUND;
    if (r != CUDA_SUCCESS) {
        pthread_mutex_unlock(&mu);
        return r;
    }
    CUmemGenericAllocationHandle v = app_value(*h);
    if (v != *h && RESERVE(swaps, 1)) {  /* as in w_import */
        pthread_mutex_unlock(&mu);
        REAL(r_release, "cuMemRelease")(*h);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    CUdeviceptr a = (CUdeviceptr)addr, base = a;
    for (int i = 0; i < n_lmaps; i++)
        if (a >= lmaps[i].va && a < lmaps[i].va + lmaps[i].size) base = lmaps[i].va;
    int i = 0;
    while (i < n_rets && rets[i].h != *h) i++;
    if (i == n_rets) PUSH(rets, ((struct lmap){ .va = base, .h = *h }));
    else rets[i].va = base;
    struct rtn *t = rtn_of(*h);
    if (!t) PUSH(rtns, ((struct rtn){ *h, 1, 0 }));
    else t->unproven |= t->open, t->open = 1;
    /* Retained between a partial load and its retry: *h is already this
     * load's (see xdrop_load_all), not to be translated again. */
    if (v != *h) PUSH(swaps, ((struct swap){ v, *h, 1, n_xdrops > 0 }));  /* reserved above */
    *h = v;
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_map: a retained handle makes the allocation
 * ineligible for "release" (xd_eligible). */
static CUresult w_retain(CUmemGenericAllocationHandle *h, void *addr)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = mem_retain(h, addr);
    gate_exit(&mgate);
    return r;
}

static __typeof__(&cuMemGetAllocationPropertiesFromHandle) r_props;

static CUresult w_props(CUmemAllocationProp *p, CUmemGenericAllocationHandle h)
{
    NOCANCEL;
    slock(&mu);
    h = real_h(h);
    pthread_mutex_unlock(&mu);
    return REAL(r_props, "cuMemGetAllocationPropertiesFromHandle")(p, h);
}

/* ── CUDA IPC on cuMem ───────────────────────────────────────────────── */

/* The driver restores neither legacy CUDA IPC imports nor the ability to
 * export a restored allocation (cuIpcOpenMemHandle: NOT_PERMITTED). So
 * cuMemAlloc of at least VMM_MIN bytes is backed by an exportable cuMem
 * allocation, and its IPC handles are ours: opening one fetches an fd from
 * the exporter's control thread and maps it like any other import, which
 * release/remap then cover. VLLM custom all-reduce shares its buffers and
 * PyTorch's (CUDA graph inputs) this way. */
#define VMM_MIN (2UL << 20)
#define IPC_MAGIC 0x4E56475348ULL  /* "NVGSH" */

/* Smaller cuMemAlloc memory stays legacy, and a legacy IPC export of it
 * makes the driver's checkpoint (610) crash the process: NULL read in the
 * restore thread, libcuda+0x352f84. So its handle is ours too ("lazy"):
 * the driver export is only made when a peer opens the handle (ipcget),
 * and a handle nobody opens (vLLM's multi-node custom all-reduce) never
 * reaches the driver. */
struct wc_ipc { uint64_t magic; int32_t pid, lazy; uint64_t base, size, key; /* xreg id */ };
_Static_assert(sizeof(struct wc_ipc) <= sizeof(CUipcMemHandle), "IPC handle too small");

static __typeof__(&cuMemAlloc) r_alloc;
static __typeof__(&cuMemFree) r_free;
static __typeof__(&cuIpcGetMemHandle) r_ipc_get;
static __typeof__(&cuIpcOpenMemHandle) r_ipc_open;
static __typeof__(&cuIpcCloseMemHandle) r_ipc_close;

static CUmemAccessDesc rw_on(CUdevice dev)
{
    CUmemAccessDesc a = { { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev }, CU_MEM_ACCESS_FLAGS_PROT_READWRITE };
    return a;
}

/* Peer access the app enabled (cuCtxEnablePeerAccess), [owner][accessor].
 * cuMemAlloc memory gets it from the driver; cuMem memory (ours, w_alloc)
 * only through cuMemSetAccess on each allocation. */
static unsigned char peer_acc[MAX_DEV][MAX_DEV];

/* Access for an allocation on dev: dev, and its peers (mu held). */
static int valloc_access(CUdevice dev, CUmemAccessDesc *a)
{
    int n = 0;
    a[n++] = rw_on(dev);
    for (int d = 0; dev < MAX_DEV && d < MAX_DEV; d++)
        if (peer_acc[dev][d]) a[n++] = rw_on(d);
    return n;
}

static CUmemAllocationProp valloc_prop(CUdevice dev)
{
    CUmemAllocationProp p = { .type = CU_MEM_ALLOCATION_TYPE_PINNED,
        .location = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = dev },
        .requestedHandleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR };
    return p;
}

/* Whether code at addr is UCX's own (libucs, libuct and its modules,
 * libucp, libucm; any copy, e.g. NIXL's bundled libuct-<hash>.so). */
static int ucx_code(void *addr)
{
    Dl_info di;
    if (!addr || !dladdr(addr, &di) || !di.dli_fname) return 0;
    const char *b = strrchr(di.dli_fname, '/');
    b = b ? b + 1 : di.dli_fname;
    return !strncmp(b, "libuc", 5) && strchr("stpm", b[5]) && (b[6] == '-' || b[6] == '.' || b[6] == '_');
}

/* UCX's own GPU memory (its rc_gda channel pools, staging buffers) stays
 * cuMemAlloc memory: UCX sets CU_POINTER_ATTRIBUTE_SYNC_MEMOPS on it, which
 * cuMem allocations do not support, and UCX frees it when it is released
 * (nvsnap_ucx.c, "release"), so nothing of it is left to save. */
static CUresult alloc_sync(CUdeviceptr *dptr, size_t size, void *caller)
{
    CUdevice dev;
    if (size < VMM_MIN || ucx_code(caller) || CU(cuCtxGetDevice, &dev) != CUDA_SUCCESS)
        return REAL(r_alloc, "cuMemAlloc_v2")(dptr, size);
    CUmemAllocationProp p = valloc_prop(dev);
    size_t gran = 0, want = size;
    CUresult r = CU(cuMemGetAllocationGranularity, &gran, &p, CU_MEM_ALLOC_GRANULARITY_MINIMUM);
    if (r != CUDA_SUCCESS) return r;
    if (!gran) return CUDA_ERROR_INVALID_VALUE;
    size = (size + gran - 1) / gran * gran;
    CUmemGenericAllocationHandle h;
    CUdeviceptr va = 0;
    if ((r = CU(cuMemCreate, &h, size, &p, 0)) != CUDA_SUCCESS) return r;
    if ((r = CU(cuMemAddressReserve, &va, size, 0, 0, 0)) != CUDA_SUCCESS) goto free_h;
    if ((r = REAL(r_map, "cuMemMap")(va, size, 0, h, 0)) != CUDA_SUCCESS) goto free_va;
    CUmemAccessDesc a[MAX_DEV + 1];
    slock(&mu);
    int na = valloc_access(dev, a);
    pthread_mutex_unlock(&mu);
    if ((r = REAL(r_set_access, "cuMemSetAccess")(va, size, a, na)) != CUDA_SUCCESS) goto unmap;
    slock(&mu);
    rtn_new(h);
    int lost = TRY_PUSH(vallocs, ((struct valloc){ va, size, h, dev, 0, NULL, NULL }));
    pthread_mutex_unlock(&mu);
    if (lost) {
        /* cuMemFree would not know it as ours: give the app the driver's
         * own cuMemAlloc instead, as without the shim. */
        REAL(r_unmap, "cuMemUnmap")(va, size);
        CU(cuMemAddressFree, va, size);
        REAL(r_release, "cuMemRelease")(h);
        return REAL(r_alloc, "cuMemAlloc_v2")(dptr, want);
    }
    start_ctl();  /* "release" must save it (valloc_drop) */
    *dptr = va;
    return CUDA_SUCCESS;
unmap:
    REAL(r_unmap, "cuMemUnmap")(va, size);
free_va:
    CU(cuMemAddressFree, va, size);
free_h:
    REAL(r_release, "cuMemRelease")(h);
    return r;
}

/* Synchronous allocations wait in the memory gate, as stream-ordered ones
 * do: from a "quiesce" until "release" or "resume", the GPU memory a
 * process holds must stay what "plan" measured, or the checkpoint copies
 * more than the tool approved, after peer nodes voted on it (see
 * plan_guard in nvsnap-gpu-suspend.c). One already past the gate when
 * "quiesce" closes it is waited for, bookkeeping included, so "plan" and
 * "release" see it. UCX's own allocations wait too (they stay cuMemAlloc
 * memory, see alloc_sync, but are GPU memory all the same). The shim's own
 * allocations call the driver directly and never wait here. */
static CUresult w_alloc_at(CUdeviceptr *dptr, size_t size, void *caller)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = alloc_sync(dptr, size, caller);
    gate_exit(&mgate);
    return r;
}

static CUresult w_alloc(CUdeviceptr *dptr, size_t size)
{
    NOCANCEL;
    return w_alloc_at(dptr, size, __builtin_return_address(0));
}

/* On Grace (driver 610) the checkpoint of a TP worker fails (OUT_OF_MEMORY)
 * once it holds a dozen or so of these allocations, while the same memory
 * from cuMemAlloc checkpoints. So "release" saves each one and frees it,
 * keeping the VA reserved; "load" or "remap" (or a peer's export request,
 * whichever comes first) re-creates it at the same VA.
 *
 * "release <store> <ckpt-dir>" saves them to a chunk store instead of host
 * memory: each STAGE_SIZE chunk goes to <store>/chunks/xx/<hash> unless an
 * identical chunk is there already (weights repeat across checkpoints of a
 * model), all-zero chunks are not stored, and <ckpt-dir>/gpu-<pid>.chunks
 * lists the chunks used. Every process saves at once, and the data stays out
 * of a CRIU image of the process. mu held, a context current. */
static CUresult stage_get(void)
{
    return stage ? CUDA_SUCCESS : REAL(r_alloc_host, "cuMemAllocHost_v2")(&stage, STAGE_SIZE);
}

/* Page-locked memory must not outlive "release" or "remap". */
static void stage_put(void)
{
    if (stage) REAL(r_free_host, "cuMemFreeHost")(stage);
    stage = NULL;
}

static inline uint64_t rotl64(uint64_t x, int r) { return (x << r) | (x >> (64 - r)); }
static inline uint64_t fmix64(uint64_t k)
{
    k ^= k >> 33; k *= 0xff51afd7ed558ccdULL; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ULL; return k ^ (k >> 33);
}

/* 128-bit content hash (four xxHash64-style lanes): identifies chunks in
 * the store. Not cryptographic; accidental collisions are negligible. */
static struct chunk chunk_hash(const void *p, size_t len)
{
    const uint64_t P1 = 0x9E3779B185EBCA87ULL, P2 = 0xC2B2AE3D27D4EB4FULL;
    const uint64_t *q = p;
    const size_t n = len / 8;
    uint64_t a = P1 + P2, b = P2, c = 0, d = 0 - P1;
    size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        a = rotl64(a + q[i] * P2, 31) * P1;
        b = rotl64(b + q[i + 1] * P2, 31) * P1;
        c = rotl64(c + q[i + 2] * P2, 31) * P1;
        d = rotl64(d + q[i + 3] * P2, 31) * P1;
    }
    for (; i < n; i++) a = rotl64(a ^ q[i] * P2, 27) * P1;
    for (size_t j = n * 8; j < len; j++) b = rotl64(b ^ ((const unsigned char *)p)[j] * P1, 11) * P2;
    /* both halves depend on every lane */
    uint64_t h0 = fmix64(a ^ rotl64(b, 17) ^ rotl64(c, 31) ^ rotl64(d, 47) ^ len);
    uint64_t h1 = fmix64(b ^ rotl64(c, 13) ^ rotl64(d, 29) ^ rotl64(a, 43) ^ (h0 * P1));
    struct chunk h = { { h0, h1 } };
    if (!h.h[0] && !h.h[1]) h.h[1] = 1;  /* 0 means "all zero" */
    return h;
}

static void chunk_path(const char *root, const struct chunk *c, char *out, size_t n)
{
    snprintf(out, n, "%s/chunks/%02x/%016llx%016llx", root, (unsigned)(c->h[0] >> 56),
             (unsigned long long)c->h[0], (unsigned long long)c->h[1]);
}

/* Chunk files bypass the page cache (O_DIRECT): buffered I/O on network
 * block storage (a PVC) ran at a third of its direct-I/O throughput,
 * and nothing re-reads a chunk soon. stage is page aligned; fall back to
 * buffered I/O for odd lengths or filesystems without O_DIRECT. */
static int chunk_open(const char *path, int flags, size_t len)
{
    if (len % 4096 == 0) {
        int fd = open(path, flags | O_DIRECT | O_CLOEXEC, 0644);
        if (fd >= 0 || errno == EEXIST) return fd;
    }
    return open(path, flags | O_CLOEXEC, 0644);
}

/* Read (pread from 0) or write len bytes of stage; returns bytes moved.
 * Some filesystems accept O_DIRECT at open and fail the I/O (EINVAL, e.g.
 * a larger alignment): carry on buffered. */
static size_t chunk_io(int fd, int wr, size_t len)
{
    size_t done = 0;
    while (done < len) {
        ssize_t k = wr ? write(fd, (char *)stage + done, len - done) : pread(fd, (char *)stage + done, len - done, done);
        int fl;
        if (k < 0 && errno == EINVAL && (fl = fcntl(fd, F_GETFL)) >= 0 && (fl & O_DIRECT) &&
            fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
        if (k < 0 && errno == EINTR) continue;
        if (k <= 0) break;
        done += k;
    }
    return done;
}

static int all_zero(const void *p, size_t len)
{
    const uint64_t *q = p;
    for (size_t i = 0; i < len / 8; i++) if (q[i]) return 0;
    for (size_t i = len / 8 * 8; i < len; i++) if (((const unsigned char *)p)[i]) return 0;
    return 1;
}

/* Write the chunk in stage to path: a temp file, synced, then renamed, so
 * neither concurrent writers nor a crash expose a partial one. Writers in
 * other pods (other pid namespaces, same pids) share the store and the
 * cache: the temp name is random and created exclusively. */
static int chunk_write(char *path, size_t len)
{
    char tmp[560];
    *strrchr(path, '/') = 0;  /* <root>/chunks/xx: create both levels */
    *strrchr(path, '/') = 0;
    mkdir(path, 0755);
    path[strlen(path)] = '/';
    mkdir(path, 0755);
    path[strlen(path)] = '/';
    int fd = -1;
    for (int i = 0; fd < 0 && i < 8; i++) {
        uint64_t r;
        /* the system call, not the glibc 2.25 wrapper: the binaries run in
         * workload images back to glibc 2.17 */
        if (syscall(SYS_getrandom, &r, sizeof(r), 0) != (long)sizeof(r)) return -1;
        snprintf(tmp, sizeof(tmp), "%s.%016llx.tmp", path, (unsigned long long)r);
        if ((fd = chunk_open(tmp, O_WRONLY | O_CREAT | O_EXCL, len)) < 0 && errno != EEXIST) return -1;
    }
    if (fd < 0) return -1;
    /* Data on disk before the name: after a crash, a chunk name must never
     * point at torn data (dedupe and cache hits trust the name). */
    int ok = chunk_io(fd, 1, len) == len && fdatasync(fd) == 0;
    close(fd);
    if (!ok || rename(tmp, path) != 0) { unlink(tmp); return -1; }
    return 0;
}

/* Copy the chunk in stage into the node cache (best effort: the store has it). */
static void cache_put(const struct chunk *c, size_t len)
{
    char path[512];
    if (!cache[0]) return;
    chunk_path(cache, c, path, sizeof(path));
    if (access(path, F_OK) != 0) chunk_write(path, len);
}

/* Store one chunk (in stage) unless already there; keep a copy in the cache. */
static CUresult chunk_put(const struct chunk *c, size_t len)
{
    char path[512];
    chunk_path(store, c, path, sizeof(path));
    if (chunk_list) fprintf(chunk_list, "%s\n", strrchr(path, '/') + 1);
    if (access(path, F_OK) == 0) st_dedup += len;
    else if (chunk_write(path, len) == 0) st_written += len;
    else return CUDA_ERROR_FILE_NOT_FOUND;
    cache_put(c, len);
    return CUDA_SUCCESS;
}

/* Read chunk c into stage: from the node cache if there (marking it used,
 * for cache-gc's LRU), else from the store. A miss does not fill the cache:
 * that would put cache writes on the restore's critical path. Saves write
 * through to it, and nvsnap-gpu-suspend cache-prefetch fills it (e.g. in
 * the background after a restore). */
static int chunk_get(const struct chunk *c, size_t len)
{
    char path[512];
    for (int from_cache = !!cache[0]; from_cache >= 0; from_cache--) {
        chunk_path(from_cache ? cache : store, c, path, sizeof(path));
        int fd = chunk_open(path, O_RDONLY, len);
        if (fd < 0) {
            if (!from_cache) logf_("chunk %s: %s", path, strerror(errno));
            continue;
        }
        size_t got = chunk_io(fd, 0, len);
        if (got == len && from_cache) futimens(fd, NULL);
        close(fd);
        if (got < len) continue;
        if (from_cache) st_hit += len;
        else st_miss += len;
        return 0;
    }
    return -1;
}

static CUresult valloc_save(struct valloc *v);

static CUresult valloc_drop(struct valloc *v)
{
    if (v->dropped) return CUDA_SUCCESS;
    int dev = push_dev_ctx(v->dev);
    if (dev < 0) return CUDA_ERROR_INVALID_CONTEXT;
    CUresult r = valloc_save(v);
    pop_ctx(dev);
    return r;
}

/* valloc_drop, with v's device current. */
static CUresult valloc_save(struct valloc *v)
{
    CUresult r = CUDA_SUCCESS;
    if (store[0]) {
        if ((r = stage_get()) != CUDA_SUCCESS) return r;
        free(v->chunks);
        if (!(v->chunks = calloc((v->size + STAGE_SIZE - 1) / STAGE_SIZE, sizeof(*v->chunks))))
            return CUDA_ERROR_OUT_OF_MEMORY;
        for (size_t o = 0; r == CUDA_SUCCESS && o < v->size; o += STAGE_SIZE) {
            size_t len = v->size - o < STAGE_SIZE ? v->size - o : STAGE_SIZE;
            if ((r = CU(cuMemcpyDtoH_v2, stage, v->va + o, len)) != CUDA_SUCCESS) break;
            if (all_zero(stage, len)) { st_zero += len; continue; }  /* "load" memsets it */
            v->chunks[o / STAGE_SIZE] = chunk_hash(stage, len);
            r = chunk_put(&v->chunks[o / STAGE_SIZE], len);
        }
    } else {
        if (!(v->save = malloc(v->size))) return CUDA_ERROR_OUT_OF_MEMORY;
        r = CU(cuMemcpyDtoH_v2, v->save, v->va, v->size);
    }
    int unmapped = 0;
    if (r == CUDA_SUCCESS && (r = REAL(r_unmap, "cuMemUnmap")(v->va, v->size)) == CUDA_SUCCESS) unmapped = 1;
    if (r == CUDA_SUCCESS && v->h) r = REAL(r_release, "cuMemRelease")(v->h);
    if (r != CUDA_SUCCESS && !unmapped) {
        free(v->save); v->save = NULL;
        free(v->chunks); v->chunks = NULL;
        return r;
    }
    /* Unmapped: the saved contents are all there is, so keep them for
     * "load", also when the release failed (its handle then leaks). */
    v->dropped = 1;
    return r;
}

static CUresult valloc_load(struct valloc *v);

static CUresult valloc_restore(struct valloc *v)
{
    if (!v->dropped) return CUDA_SUCCESS;
    int dev = push_dev_ctx(v->dev);
    if (dev < 0) return CUDA_ERROR_INVALID_CONTEXT;
    CUresult r = valloc_load(v);
    pop_ctx(dev);
    return r;
}

/* valloc_restore, with v's device current. */
static CUresult valloc_load(struct valloc *v)
{
    if (v->chunks && stage_get() != CUDA_SUCCESS) return CUDA_ERROR_OUT_OF_MEMORY;
    CUmemAllocationProp p = valloc_prop(v->dev);
    CUmemGenericAllocationHandle h;
    CUresult r = CU(cuMemCreate, &h, v->size, &p, 0);
    if (r != CUDA_SUCCESS) return r;
    rtn_new(h);
    CUmemAccessDesc a[MAX_DEV + 1];
    int na = valloc_access(v->dev, a);
    if ((r = REAL(r_map, "cuMemMap")(v->va, v->size, 0, h, 0)) == CUDA_SUCCESS &&
        (r = REAL(r_set_access, "cuMemSetAccess")(v->va, v->size, a, na)) == CUDA_SUCCESS) {
        if (!v->chunks) r = CU(cuMemcpyHtoD_v2, v->va, v->save, v->size);
        for (size_t o = 0; v->chunks && r == CUDA_SUCCESS && o < v->size; o += STAGE_SIZE) {
            size_t len = v->size - o < STAGE_SIZE ? v->size - o : STAGE_SIZE;
            const struct chunk *c = &v->chunks[o / STAGE_SIZE];
            if (!c->h[0] && !c->h[1]) { r = CU(cuMemsetD8_v2, v->va + o, 0, len); continue; }
            if (chunk_get(c, len) != 0) { r = CUDA_ERROR_FILE_NOT_FOUND; break; }
            r = CU(cuMemcpyHtoD_v2, v->va + o, stage, len);
        }
    }
    if (r != CUDA_SUCCESS) {
        REAL(r_unmap, "cuMemUnmap")(v->va, v->size);
        REAL(r_release, "cuMemRelease")(h);
        return r;
    }
    for (int i = 0; i < n_xregs; i++) if (xregs[i].va == v->va && xregs[i].h) xregs[i].h = h;
    v->h = h;
    free(v->save);
    v->save = NULL;
    free(v->chunks);
    v->chunks = NULL;
    v->dropped = 0;
    return CUDA_SUCCESS;
}

/* ── The app's own allocations (see struct xdrop) ─────────────────── */

/* lmaps[k] is an allocation the app created, shared or not, mapped once
 * from offset 0 (mu held); the driver maps an allocation only whole
 * (cuMemMap of part of one: NOT_SUPPORTED on 610). One the app shares with
 * nobody and holds a reference to besides the one "release" drops (a
 * handle from cuMemRetainAllocationHandle not released yet) is left to the
 * driver: that reference would keep the old memory past "release". A
 * shared one is saved with a retain open (its old backing stays resident).
 * One with a retain unproven (struct rtn) is left to the driver, shared or
 * not: the app may hold a handle "load" would not translate. One
 * whose retained handles were released again is saved: UCX (cuda_copy's
 * memory type check, cuda_ipc) and NCCL (buffer registration) retain and
 * release at once, on the KV cache too. */
/* NULL when lmaps[k] is eligible, else why not (the "left to driver" line's names). */
static const char *xd_why_not(int k)
{
    const struct lmap *l = &lmaps[k];
    if (l->off) return "offset";
    /* Another live mapping of the same allocation (another lmap, or the
     * cuMemAlloc mapping it aliases through a retained handle) would keep
     * the backing, and see none of what "load" restores: never dropped. */
    for (int j = 0; j < n_lmaps; j++)
        if (j != k && lmaps[j].h == l->h) return "multi";
    for (int j = 0; j < n_vallocs; j++)
        if (!vallocs[j].dropped && vallocs[j].h == l->h) return "valloc";
    for (int j = 0; j < n_vallocs; j++)
        if (l->va >= vallocs[j].va && l->va < vallocs[j].va + vallocs[j].size) return "valloc";
    /* A retain the app may still hold, open or unproven, shared or not:
     * "load" gives back one reference and translates the values it knows,
     * so the retained handle would name the old memory, or share the
     * replacement's one reference with the create handle. Left to the
     * driver (a peer's re-import of a shared one then fails, never a
     * wrong copy). */
    return rtn_held(l->h) ? "retained" : NULL;
}

static int xd_eligible(int k) { return !xd_why_not(k); }

/* Does "release" save and free lmaps[k] (mu held)? *save, and in x what
 * it saves it with. "quiesce" asks too (see do_quiesce). Eligible but not
 * saved, *left (unless NULL) says why for the "left to driver" line: 1 not
 * device or host memory, 2 host memory no GPU maps. */
static CUresult xd_probe(int k, struct xdrop *x, int *save, int *left)
{
    const struct lmap *l = &lmaps[k];
    *save = 0;
    if (left) *left = 0;
    if (!xd_eligible(k)) return CUDA_SUCCESS;
    memset(x, 0, sizeof(*x));
    x->va = l->va;
    x->size = l->size;
    x->old = l->h;
    x->app_rel = l->app_rel;  /* shared memory is saved with an open retain, never an unproven one */
    x->host = l->host;
    CUmemGenericAllocationHandle rh;  /* the app's handle may be released */
    CUresult r = CU(cuMemRetainAllocationHandle, &rh, (void *)(uintptr_t)l->va);
    if (r != CUDA_SUCCESS) return r;
    r = CU(cuMemGetAllocationPropertiesFromHandle, &x->prop, rh);
    REAL(r_release, "cuMemRelease")(rh);
    if (r != CUDA_SUCCESS) return r;
    int host = x->prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA;
    if (x->prop.location.type != CU_MEM_LOCATION_TYPE_DEVICE && !host) {
        if (left) *left = 1;
        return CUDA_SUCCESS;
    }
    int ndev = 0;
    CU(cuDeviceGetCount, &ndev);
    x->sv.dev = host ? -1 : x->prop.location.id;
    for (int d = 0; d < ndev && d < MAX_DEV; d++) {
        CUmemLocation loc = { .type = CU_MEM_LOCATION_TYPE_DEVICE, .id = d };
        unsigned long long f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
        if (CU(cuMemGetAccess, &f, &loc, l->va) == CUDA_SUCCESS && f != CU_MEM_ACCESS_FLAGS_PROT_NONE) {
            x->acc[x->na++] = (CUmemAccessDesc){ loc, (CUmemAccess_flags)f };
            if (x->sv.dev < 0) x->sv.dev = d;  /* host memory: copied through a device that maps it */
        }
    }
    if (host) {
        unsigned long long f = CU_MEM_ACCESS_FLAGS_PROT_NONE;
        if (CU(cuMemGetAccess, &f, &x->prop.location, l->va) == CUDA_SUCCESS && f != CU_MEM_ACCESS_FLAGS_PROT_NONE)
            x->acc[x->na++] = (CUmemAccessDesc){ x->prop.location, (CUmemAccess_flags)f };
        if (x->sv.dev < 0) {
            if (left) *left = 2;
            return CUDA_SUCCESS;
        }
    }
    *save = 1;
    return CUDA_SUCCESS;
}

/* Does "release" free the physical allocation whose driver handle is h
 * (mu held)? Counted by allocation, never by address: an allocation can be
 * mapped at several addresses (an alias through a retained handle) and
 * referenced by several handles. Its backing is freed only when "release"
 * drops every live mapping of it and every reference to it:
 *   - mappings: the shim's own cuMemAlloc mapping (valloc) and each of the
 *     app's mappings of it (lmaps). "release" drops a valloc (valloc_drop)
 *     and the lmaps it finds eligible (xd_eligible);
 *   - references: "release" drops the shim's (a valloc's, or an lmap
 *     "load" re-created: ours) and the app's cuMemCreate one of an eligible
 *     lmap the app has not released (see xdrop_save_all). References are
 *     never counted: a retain the app may still hold (rtn_held, also one
 *     whose release could not be paired with it) keeps the backing.
 * Anything left, or unsure, keeps the backing resident, so "plan" must not
 * credit it: at worst memory is left in place, never a wrong copy.
 * Imports, of the app's own exports too, are not counted: "release"
 * unmaps and releases every one (do_release) before the allocations. */
static int release_frees(CUmemGenericAllocationHandle h)
{
    int nmap = 0, nmap_dropped = 0;
    for (int i = 0; i < n_vallocs; i++)
        if (!vallocs[i].dropped && vallocs[i].h == h) nmap++, nmap_dropped++;
    for (int k = 0; k < n_lmaps; k++)
        if (lmaps[k].h == h) nmap++, nmap_dropped += xd_eligible(k);
    return nmap && nmap == nmap_dropped && !rtn_held(h);
}

/* "plan": the GPU memory "release" would save and free, without doing it:
 * each physical allocation it frees (release_frees), counted once, if it
 * is device memory. The tool subtracts it from what NVML says the process
 * holds, to tell before any process releases whether the driver
 * checkpoint will fit in host memory. Second number: what "release"
 * copies (every allocation it saves, xd_eligible) that no GPU memory it
 * frees pays for: each HOST_NUMA one, whether a GPU has access now or not
 * (the app may grant it after "plan"), and each device one whose backing
 * stays resident (a retained reference: release_frees). Without a store
 * those copies go to host memory on top of the driver checkpoint, so the
 * tool adds them (invariants 5, 11: a release must not run out of memory
 * part way; counted from above, never below).
 * The allocations are chosen under mu; their properties are read after mu
 * is dropped, so no driver call is made under it here (the shim's locking
 * rule, #3990). "plan" follows "quiesce", so the memory gate holds the
 * app's maps, unmaps, retains, releases, exports and allocations
 * meanwhile. */
struct plan_item { CUdeviceptr va; size_t size; int device; int saved; int frees; };
static void do_plan(char *reply, size_t n)
{
    if (lock_ctl()) { snprintf(reply, n, "err busy (state lock)"); return; }
    struct plan_item *it = calloc((size_t)n_vallocs + 2 * (size_t)n_lmaps + 1, sizeof(*it));
    if (!it) { pthread_mutex_unlock(&mu); snprintf(reply, n, "err busy (no memory)"); return; }
    int ni = 0;
    unsigned long long b = 0, hb = 0;
    for (int i = 0; i < n_vallocs; i++) {
        const struct valloc *v = &vallocs[i];
        if (v->dropped) continue;
        if (release_frees(v->h)) it[ni++] = (struct plan_item){ v->va, v->size, 1, 0, 1 };  /* device */
        else hb += v->size;  /* valloc_drop copies it all the same; the app's reference keeps the backing */
    }
    for (int k = 0; k < n_lmaps; k++) {
        const struct lmap *l = &lmaps[k];
        int seen = 0;  /* each allocation once, by handle */
        for (int i = 0; !seen && i < n_vallocs; i++) seen = !vallocs[i].dropped && vallocs[i].h == l->h;
        for (int j = 0; !seen && j < k; j++) seen = lmaps[j].h == l->h;
        if (!seen && release_frees(l->h)) it[ni++] = (struct plan_item){ l->va, l->size, 0, 0, 1 };
    }
    for (int k = 0; k < n_lmaps; k++)  /* what xdrop_save_all copies */
        if (xd_eligible(k))
            it[ni++] = (struct plan_item){ lmaps[k].va, lmaps[k].size, 0, 1, release_frees(lmaps[k].h) };
    pthread_mutex_unlock(&mu);
    int unknown = 0;
    for (int i = 0; !unknown && i < ni; i++) {
        if (!it[i].device) {
            CUmemGenericAllocationHandle rh;
            CUmemAllocationProp prop;
            /* Unknown is not 0: "release" may read it and copy it (busy:
             * the tool quiesces again, never releases on this plan). */
            if (CU(cuMemRetainAllocationHandle, &rh, (void *)(uintptr_t)it[i].va) != CUDA_SUCCESS) { unknown = 1; continue; }
            CUresult r = CU(cuMemGetAllocationPropertiesFromHandle, &prop, rh);
            REAL(r_release, "cuMemRelease")(rh);
            if (r != CUDA_SUCCESS) { unknown = 1; continue; }
            int host = prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA;
            if (it[i].saved) {
                if (host || (prop.location.type == CU_MEM_LOCATION_TYPE_DEVICE && !it[i].frees)) hb += it[i].size;
                continue;
            }
            if (prop.location.type != CU_MEM_LOCATION_TYPE_DEVICE) continue;
        }
        b += it[i].size;
    }
    free(it);
    if (unknown) snprintf(reply, n, "err busy (allocation properties unreadable)");
    else snprintf(reply, n, "ok plan %llu %llu", b, hb);
}

/* "release": save and free them (mu held). */
static CUresult xdrop_save_all(int *nx, size_t *nb)
{
    CUresult r = CUDA_SUCCESS;
    xd_left_host = xd_left_numa = 0;
    xd_left_host_b = xd_left_numa_b = 0;
    for (int k = 0; r == CUDA_SUCCESS && k < n_lmaps; k++) {
        /* xd_probe returns at once for these. */
        if (!xd_eligible(k)) continue;
        /* Its record first, before any driver call: once saved and freed,
         * "load" needs it. */
        if (RESERVE(xdrops, 1)) { r = CUDA_ERROR_OUT_OF_MEMORY; break; }
        struct lmap *l = &lmaps[k];
        struct xdrop x;
        int save = 0, left = 0;
        if ((r = xd_probe(k, &x, &save, &left)) != CUDA_SUCCESS) break;
        if (left == 1) xd_left_host++, xd_left_host_b += l->size;
        if (left == 2) xd_left_numa++, xd_left_numa_b += l->size;
        if (!save) continue;
        if (x.prop.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA) {
            int dn = dev_numa(x.sv.dev);
            x.numa = dn == x.prop.location.id ? dn : -1;
            logf_("shared host allocation %#llx+%zu: NUMA node %d, GPU %d's node %d%s", (unsigned long long)l->va,
                  l->size, x.prop.location.id, x.sv.dev, dn, x.numa >= 0 ? " (follows its GPU)" : "");
        } else {
            x.numa = -1;
        }
        x.sv.va = l->va;
        x.sv.size = l->size;
        /* Drop the app's reference (its handle then stands for the new
         * allocation, see swaps) or ours; one the app released already
         * goes with the unmap. */
        x.sv.h = (l->ours || !x.app_rel) ? l->h : 0;
        int dev = push_dev_ctx(x.sv.dev);
        if (dev < 0) { r = CUDA_ERROR_INVALID_CONTEXT; break; }
        r = valloc_save(&x.sv);
        pop_ctx(dev);
        if (x.sv.dropped && x.sv.h) host_mark(x.sv.h, 0);  /* released: x.host keeps it */
        if (r != CUDA_SUCCESS && !x.sv.dropped) break;
        PUSH(xdrops, x);  /* reserved above; dropped, also when its handle's release failed: "load" maps it again */
        (*nx)++;
        *nb += x.size;
        if (r != CUDA_SUCCESS) break;
    }
    return r;
}

/* "load": create them again in place (mu held). */
static CUresult xdrop_load_all(int *nx, size_t *nb, char *reply, size_t n)
{
    CUresult r = CUDA_SUCCESS;
    int i = 0;
    /* Each one whose handle the app still holds, and that no swap already
     * translates, needs a new swap (below): room for all, before any. */
    int need = 0;
    for (int j = 0; j < n_xdrops; j++) {
        if (xdrops[j].app_rel) continue;
        int s = 0;  /* the swap the loop below takes for it, if any */
        while (s < n_swaps && (swaps[s].loaded || swaps[s].cur_h != xdrops[j].old)) s++;
        need += s == n_swaps || swaps[s].ret;  /* else translated in place */
    }
    if (RESERVE(swaps, need)) {
        snprintf(reply, n, "err load %d shared allocation(s): out of memory", n_xdrops);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    for (; r == CUDA_SUCCESS && i < n_xdrops; i++) {
        struct xdrop *x = &xdrops[i];
        if (x->sv.chunks && stage_get() != CUDA_SUCCESS) {
            r = CUDA_ERROR_OUT_OF_MEMORY;
            snprintf(reply, n, "err load shared allocation %#llx+%zu: no staging buffer (out of memory)",
                     (unsigned long long)x->va, x->size);
            break;
        }
        int dev = push_dev_ctx(x->sv.dev);
        if (dev < 0) { r = CUDA_ERROR_INVALID_CONTEXT; break; }
        int numa = x->numa >= 0 ? dev_numa(x->sv.dev) : -1;
        if (x->numa >= 0 && numa < 0)
            logf_("shared host allocation %#llx+%zu: GPU %d's NUMA node unknown; keeping node %d",
                  (unsigned long long)x->va, x->size, x->sv.dev, x->numa);
        if (numa >= 0 && numa != x->numa) {
            /* Host memory the app put on its GPU's NUMA node (NCCL's SHM
             * buffers do) goes on the node of the GPU it has now. A restore
             * onto other GPUs may change it, and CUDA creates pinned host
             * memory only on a node one of the process's GPUs sits on
             * (INVALID_VALUE otherwise): four GPUs all on node 0 cannot
             * have it on node 1. The CPU's access follows it. */
            for (int a = 0; a < x->na; a++)
                if (x->acc[a].location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA && x->acc[a].location.id == x->numa)
                    x->acc[a].location.id = numa;
            logf_("shared host allocation %#llx+%zu: NUMA node %d -> %d (its GPU's now)",
                  (unsigned long long)x->va, x->size, x->numa, numa);
            x->prop.location.id = x->numa = numa;
        }
        CUmemGenericAllocationHandle nh = 0;
        CUmemAllocationProp p = x->prop;
        const char *step = "cuMemCreate";
        r = REAL(r_mem_create, "cuMemCreate")(&nh, x->size, &p, 0);
        if (r == CUDA_ERROR_NOT_PERMITTED && (p.requestedHandleTypes & CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR)) {
            p.requestedHandleTypes &= ~CU_MEM_HANDLE_TYPE_FABRIC;  /* see "IMEX channel" */
            r = REAL(r_mem_create, "cuMemCreate")(&nh, x->size, &p, 0);
        }
        if (r == CUDA_ERROR_INVALID_VALUE && p.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA && x->host) {
            /* The driver reports an allocation created at
             * CU_MEM_LOCATION_TYPE_HOST as HOST_NUMA (node 0 on 610), and
             * those properties create nothing: create it at HOST again.
             * Only such a one: one created at HOST_NUMA node N is created
             * there or not at all (the error names the node), never moved
             * to another node silently. */
            CUmemAllocationProp hp = p;
            hp.location.type = CU_MEM_LOCATION_TYPE_HOST;
            hp.location.id = 0;
            if ((r = REAL(r_mem_create, "cuMemCreate")(&nh, x->size, &hp, 0)) == CUDA_SUCCESS) {
                logf_("shared host allocation %#llx+%zu: HOST_NUMA node %d does not create it; created at HOST",
                      (unsigned long long)x->va, x->size, p.location.id);
                x->prop = p = hp;
                x->numa = -1;
            }
        }
        if (r == CUDA_SUCCESS) rtn_new(nh);
        int mapped = 0;
        if (r == CUDA_SUCCESS && (step = "cuMemMap", r = REAL(r_map, "cuMemMap")(x->va, x->size, 0, nh, 0)) == CUDA_SUCCESS) {
            mapped = 1;
            /* Copied in with write access; read-only mappings get theirs after. */
            CUmemAccessDesc rw[MAX_DEV + 1];
            int ro = 0;
            for (int a = 0; a < x->na; a++) {
                rw[a] = x->acc[a];
                ro |= rw[a].flags != CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
                rw[a].flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            }
            if (x->na) step = "cuMemSetAccess", r = REAL(r_set_access, "cuMemSetAccess")(x->va, x->size, rw, x->na);
            if (r == CUDA_SUCCESS) step = "copy";
            const struct valloc *v = &x->sv;
            if (r == CUDA_SUCCESS && !v->chunks && v->save) r = CU(cuMemcpyHtoD_v2, v->va, v->save, v->size);
            for (size_t o = 0; v->chunks && r == CUDA_SUCCESS && o < v->size; o += STAGE_SIZE) {
                size_t len = v->size - o < STAGE_SIZE ? v->size - o : STAGE_SIZE;
                const struct chunk *c = &v->chunks[o / STAGE_SIZE];
                if (!c->h[0] && !c->h[1]) { r = CU(cuMemsetD8_v2, v->va + o, 0, len); continue; }
                if (chunk_get(c, len) != 0) { r = CUDA_ERROR_FILE_NOT_FOUND; break; }
                r = CU(cuMemcpyHtoD_v2, v->va + o, stage, len);
            }
            if (r == CUDA_SUCCESS && ro) step = "cuMemSetAccess", r = REAL(r_set_access, "cuMemSetAccess")(x->va, x->size, x->acc, x->na);
        }
        pop_ctx(dev);
        if (r != CUDA_SUCCESS) {
            if (mapped) REAL(r_unmap, "cuMemUnmap")(x->va, x->size);
            if (nh) REAL(r_release, "cuMemRelease")(nh);
            /* Which call failed, on which device, granting access to which
             * locations: the error alone does not tell a refused peer
             * access from a bad address. */
            char accs[96] = "";
            for (int a = 0, o = 0; a < x->na && o < (int)sizeof(accs) - 12; a++)
                o += snprintf(accs + o, sizeof(accs) - o, "%s%d:%d/%d", a ? "," : "", (int)x->acc[a].location.type,
                              x->acc[a].location.id, (int)x->acc[a].flags);
            snprintf(reply, n, "err load shared allocation %#llx+%zu (%s on %s %d, handle types %#x, access [%s]): %s",
                     (unsigned long long)x->va, x->size, step,
                     p.location.type == CU_MEM_LOCATION_TYPE_HOST_NUMA ? "host NUMA node"
                     : p.location.type == CU_MEM_LOCATION_TYPE_HOST ? "host" : "device",
                     p.location.id, (unsigned)p.requestedHandleTypes, accs, errstr(r));
            break;
        }
        x->nh = nh;
        host_mark(nh, x->host);  /* a remap of it is still one created at HOST */
        for (int l = 0; l < n_lmaps; l++)  /* by VA: unambiguous */
            if (lmaps[l].va == x->va && lmaps[l].size == x->size) {
                lmaps[l].h = nh;
                lmaps[l].app_rel = x->app_rel;
                lmaps[l].ours = x->app_rel;  /* nobody else releases it */
                lmaps[l].ckpt = 0;
            }
        free(x->sv.save);
        free(x->sv.chunks);
        x->sv.save = NULL;
        x->sv.chunks = NULL;
        (*nx)++;
        *nb += x->size;
    }
    int done = i;  /* xdrops[0..done) are loaded */
    /* The new allocations take the old ones' place (as in replace_alloc).
     * Old handle values are free again and a new handle may reuse one, so
     * each reference is translated once, from its value before the load: a
     * retry after a partial load skips what that load already moved (loaded),
     * whose new value may equal a pending entry's old one. */
    for (int j = 0; j < n_mcbinds; j++)
        for (int k = 0; !mcbinds[j].loaded && k < done; k++)
            if (mcbinds[j].memh == xdrops[k].old) { mcbinds[j].memh = xdrops[k].nh; mcbinds[j].loaded = 1; break; }
    for (int j = 0; j < n_swaps; j++)
        for (int k = 0; !swaps[j].loaded && k < done; k++)
            if (swaps[j].cur_h == xdrops[k].old) {
                swaps[j].cur_h = xdrops[k].nh;
                swaps[j].loaded = 1;
                if (!swaps[j].ret && !xdrops[k].app_rel) xdrops[k].app_rel = -1;  /* the app's handle */
                break;
            }
    for (int k = 0; k < done; k++)  /* none yet: the app's handle is the old one */
        if (!xdrops[k].app_rel) PUSH(swaps, ((struct swap){ xdrops[k].old, xdrops[k].nh, 0, 1 }));  /* reserved above */
    /* Keep what is not loaded yet, for a retry. */
    if (done > 0) {
        memmove(xdrops, xdrops + done, (n_xdrops - done) * sizeof(*xdrops));
        n_xdrops -= done;
    }
    return r;
}

static CUresult mem_free(CUdeviceptr va);

/* In the memory gate, as w_unmap: after "quiesce" a free of memory a
 * peer imported (CUDA IPC) would lose the bytes the peer still maps, past
 * the checks "quiesce" made; it waits until the checkpoint is over. */
static CUresult w_free(CUdeviceptr va)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = mem_free(va);
    gate_exit(&mgate);
    return r;
}

/* A step of mem_free failed: keep what is done for the retry (mu not held). */
static CUresult vfree_keep(struct vfree f, CUresult r)
{
    slock(&mu);
    (void)TRY_PUSH(vfrees, f);  /* lost (no memory): untracked, so "quiesce" refuses too */
    pthread_mutex_unlock(&mu);
    return r;
}

static CUresult mem_free(CUdeviceptr va)
{
    slock(&mu);
    for (int k = 0; k < n_vfrees; k++)
        if (vfrees[k].va == va) {  /* a retry: do what is left */
            struct vfree f = vfrees[k];
            DEL(vfrees, k);
            pthread_mutex_unlock(&mu);
            CUresult r;
            if (f.done < 1) {
                if ((r = REAL(r_unmap, "cuMemUnmap")(f.va, f.size)) != CUDA_SUCCESS) return vfree_keep(f, r);
                f.done = 1;
            }
            if (f.done < 2) {
                if ((r = REAL(r_release, "cuMemRelease")(f.h)) != CUDA_SUCCESS) return vfree_keep(f, r);
                f.done = 2;
            }
            if ((r = CU(cuMemAddressFree, f.va, f.size)) != CUDA_SUCCESS) return vfree_keep(f, r);
            return r;
        }
    int i = 0;
    while (i < n_vallocs && vallocs[i].va != va) i++;
    if (i == n_vallocs) {
        pthread_mutex_unlock(&mu);
        return REAL(r_free, "cuMemFree_v2")(va);
    }
    struct valloc v = vallocs[i];
    DEL(vallocs, i);
    /* Exported by CUDA IPC (w_ipc_get registers vallocs with h): its id
     * is recorded as freed (ipc_freed) only once the driver unmapped and
     * released it here, the proof importers may rely on. Until then, and
     * if either fails, "live" answers "err gone" (refused). */
    unsigned long long ids[8];
    int nid = 0, lost = 0;
    for (int x = 0; x < n_xregs; x++)
        if (xregs[x].va == v.va && xregs[x].h == v.h) {
            if (nid < 8) ids[nid++] = xregs[x].id;
            else lost = 1;
        }
    xreg_kill(v.va, v.size);
    pthread_mutex_unlock(&mu);
    CU(cuCtxSynchronize);  /* cuMemFree waits for work using it; cuMemUnmap does not */
    /* A step that fails keeps the free for a retry (vfrees); its export
     * ids stay unrecorded as freed, so "live" keeps refusing them. */
    struct vfree f = { v.va, v.size, v.h, 0 };
    CUresult rr = REAL(r_unmap, "cuMemUnmap")(v.va, v.size);
    if (rr != CUDA_SUCCESS) return vfree_keep(f, rr);
    f.done = 1;
    if ((rr = REAL(r_release, "cuMemRelease")(v.h)) != CUDA_SUCCESS) return vfree_keep(f, rr);
    f.done = 2;
    if (nid) {
        slock(&mu);
        for (int k = 0; k < nid; k++)
            if (n_ipc_freed < IPC_FREED_MAX && !ipc_freed_has(ids[k])) ipc_freed[n_ipc_freed++] = ids[k];
        pthread_mutex_unlock(&mu);
    }
    if (lost) logf_("cuMemFree %#llx: more than 8 export ids; the rest are not recorded as freed", (unsigned long long)v.va);
    CUresult rf = CU(cuMemAddressFree, v.va, v.size);
    return rf != CUDA_SUCCESS ? vfree_keep(f, rf) : rf;
}

static CUresult w_ipc_get(CUipcMemHandle *out, CUdeviceptr p)
{
    NOCANCEL;
    struct wc_ipc w = { .magic = IPC_MAGIC, .pid = getpid() };
    slock(&mu);
    for (int i = 0; i < n_vallocs && !w.size; i++)
        if (p >= vallocs[i].va && p < vallocs[i].va + vallocs[i].size) {
            w.base = vallocs[i].va;
            w.size = vallocs[i].size;
            w.key = xreg_id(vallocs[i].va, vallocs[i].h);  /* same id for the same allocation */
        }
    pthread_mutex_unlock(&mu);
    /* Its key could not be recorded: no importer would find it. The memory
     * is the shim's (cuMemCreate), not the driver's legacy IPC kind, so the
     * driver's call cannot take over: fail as the driver would. */
    if (w.size && !w.key) return CUDA_ERROR_OUT_OF_MEMORY;
    if (!w.size) {
        int legacy = 0;
        CUdeviceptr base = 0;
        size_t size = 0;
        if (CU(cuPointerGetAttribute, &legacy, CU_POINTER_ATTRIBUTE_IS_LEGACY_CUDA_IPC_CAPABLE, p) != CUDA_SUCCESS ||
            !legacy || CU(cuMemGetAddressRange, &base, &size, p) != CUDA_SUCCESS)
            return REAL(r_ipc_get, "cuIpcGetMemHandle")(out, p);
        w.base = base;
        w.size = size;
        w.lazy = 1;
        if (getenv("NVSNAP_GPUSHARE_DEBUG")) logf_("IPC get %#llx+%zu: lazy (legacy memory)", (unsigned long long)base, size);
    }
    start_ctl();
    memset(out, 0, sizeof(*out));
    memcpy(out, &w, sizeof(w));
    return CUDA_SUCCESS;
}

static CUresult ipc_open(CUdeviceptr *out, CUipcMemHandle hd, unsigned flags)
{
    struct wc_ipc w;
    memcpy(&w, &hd, sizeof(w));
    if (w.magic != IPC_MAGIC) {
        CUresult r = REAL(r_ipc_open, "cuIpcOpenMemHandle_v2")(out, hd, flags);
        if (r == CUDA_SUCCESS) __atomic_add_fetch(&n_legacy, 1, __ATOMIC_SEQ_CST);
        return r;
    }
    start_ctl();
    char req[64], rep[256] = "";
    int fd = -1;
    if (w.lazy) {
        CUipcMemHandle lh;
        snprintf(req, sizeof(req), "ipcget %llu", (unsigned long long)w.base);
        if (w.pid == getpid() || request(w.pid, req, -1, rep, sizeof(rep), NULL) < 0 || strncmp(rep, "ok ", 3) ||
            hex_decode(rep + 3, (unsigned char *)lh.reserved, sizeof(lh.reserved)) < 0) {
            logf_("IPC open: legacy export from pid %d failed: %s", w.pid, w.pid == getpid() ? "own handle" : rep);
            return CUDA_ERROR_INVALID_HANDLE;
        }
        CUresult r = REAL(r_ipc_open, "cuIpcOpenMemHandle_v2")(out, lh, flags);
        if (r == CUDA_SUCCESS) __atomic_add_fetch(&n_legacy, 1, __ATOMIC_SEQ_CST);
        return r;
    }
    snprintf(req, sizeof(req), "export %llu", (unsigned long long)w.key);
    if (request(w.pid, req, -1, rep, sizeof(rep), &fd) < 0 || fd < 0) {
        logf_("IPC open: export from pid %d failed: %s", w.pid, fd < 0 ? rep : strerror(errno));
        return CUDA_ERROR_INVALID_HANDLE;
    }
    CUmemGenericAllocationHandle h;
    CUresult r = REAL(r_import, "cuMemImportFromShareableHandle")(&h, (void *)(uintptr_t)fd,
                                                                CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR);
    close(fd);
    if (r != CUDA_SUCCESS) return r;
    CUdevice dev;
    CUdeviceptr va = 0;
    CUmemAccessDesc a[MAX_DEV + 1];
    int na;
    if ((r = CU(cuCtxGetDevice, &dev)) != CUDA_SUCCESS) goto release;
    slock(&mu);
    na = valloc_access(dev, a);  /* opened in this context: its peers have access too */
    pthread_mutex_unlock(&mu);
    if (na > MAX_ACC) na = MAX_ACC;
    if ((r = CU(cuMemAddressReserve, &va, w.size, 0, 0, 0)) != CUDA_SUCCESS) goto release;
    if ((r = REAL(r_map, "cuMemMap")(va, w.size, 0, h, 0)) != CUDA_SUCCESS) goto free_va;
    if ((r = REAL(r_set_access, "cuMemSetAccess")(va, w.size, a, na)) != CUDA_SUCCESS) {
        REAL(r_unmap, "cuMemUnmap")(va, w.size);
        goto free_va;
    }
    slock(&mu);
    /* Without its record, cuIpcCloseMemHandle would pass our VA to the
     * driver's: undo it, as an out-of-memory driver would have failed. */
    if (RESERVE(imps, 1) || RESERVE(maps, 1)) {
        pthread_mutex_unlock(&mu);
        REAL(r_unmap, "cuMemUnmap")(va, w.size);
        r = CUDA_ERROR_OUT_OF_MEMORY;
        goto free_va;
    }
    rtn_new(h);  /* a new handle, as at w_import */
    /* The mapping holds the memory: track it as released by the app. */
    PUSH(imps, ((struct imp){ .app_h = h, .cur_h = h, .peer = w.pid, .key = w.key, .app_released = 1 }));
    struct map m = { .va = va, .size = w.size, .imp = n_imps - 1, .ipc = 1, .nacc = na };
    memcpy(m.acc, a, na * sizeof(*a));
    PUSH(maps, m);
    pthread_mutex_unlock(&mu);
    REAL(r_release, "cuMemRelease")(h);
    *out = va;
    return CUDA_SUCCESS;
free_va:
    CU(cuMemAddressFree, va, w.size);
release:
    REAL(r_release, "cuMemRelease")(h);
    return r;
}

/* Cover the import through publication, including the legacy path's
 * count. Quiesce must see the whole open or wait for it to finish. */
static CUresult w_ipc_open(CUdeviceptr *out, CUipcMemHandle hd, unsigned flags)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = ipc_open(out, hd, flags);
    gate_exit(&mgate);
    return r;
}

static CUresult w_ipc_close(CUdeviceptr va)
{
    NOCANCEL;
    size_t size = 0;
    slock(&mu);
    for (int i = n_maps - 1; i >= 0; i--)
        if (maps[i].ipc && maps[i].va == va) size = maps[i].size;
    pthread_mutex_unlock(&mu);
    if (!size) {
        CUresult r = REAL(r_ipc_close, "cuIpcCloseMemHandle")(va);
        if (r == CUDA_SUCCESS) __atomic_sub_fetch(&n_legacy, 1, __ATOMIC_SEQ_CST);
        return r;
    }
    /* In the memory gate, as w_unmap, and decided there: a checkpoint
     * while this waited may have put the dead allocation over the range
     * (dead_map), one mapping per granule, or taken it away. Dead: unmap
     * this range only; the dead allocation stays, for other ranges, until
     * "release" or exit. The record goes only once the reservation is
     * freed: a failed free keeps it with every granule gone, so a retried
     * close frees it again instead of taking the driver's own close. */
    __typeof__(&cuMemAddressFree) afree = (__typeof__(&cuMemAddressFree))cuda_sym("cuMemAddressFree");  /* before mu */
    CU(cuCtxSynchronize);
    gate_enter(&mgate);
    slock(&mu);
    int i = n_maps - 1;
    while (i >= 0 && !(maps[i].ipc && maps[i].va == va)) i--;
    CUresult r;
    if (i >= 0 && maps[i].dead) {
        size = maps[i].size;
        /* The "every granule gone" record a failed free below needs,
         * reserved first: out of memory, nothing changes (never abort()). */
        unsigned char *all = malloc(maps[i].size / maps[i].dead);
        if (!all) {
            pthread_mutex_unlock(&mu);
            gate_exit(&mgate);
            return CUDA_ERROR_OUT_OF_MEMORY;
        }
        if ((r = dead_unmap(&maps[i])) == CUDA_SUCCESS) {
            if ((r = afree ? afree(va, size) : CUDA_ERROR_NOT_FOUND) == CUDA_SUCCESS) {
                DEL(maps, i);
                imps_forget();
                imps_trim();
            } else {  /* unmapped, not freed: every granule is gone */
                size_t ng = maps[i].size / maps[i].dead;
                free(maps[i].gone);  /* NULL: dead_unmap freed it */
                maps[i].gone = all, all = NULL;
                memset(maps[i].gone, 1, ng);
                maps[i].down = 1;
            }
        }
        free(all);
        pthread_mutex_unlock(&mu);
        gate_exit(&mgate);
        return r;
    }
    pthread_mutex_unlock(&mu);
    r = mem_unmap(va, size);
    gate_exit(&mgate);
    return r == CUDA_SUCCESS ? CU(cuMemAddressFree, va, size) : r;
}

/* Fabric handles (IMEX). The shim never hides them: the workload sees
 * fabric support exactly as the driver reports it, and its fabric creates
 * reach the driver. Hiding it changed the workload's code path (an engine
 * whose MNNVL handle export fails takes a fallback, or fails). What cannot
 * be checkpointed is refused at "quiesce" instead, and the workload runs on.
 *
 * One pod's fabric use needs no more than the path every pod takes: at
 * "load" the shim subscribes to the IMEX channel again (imex_resubscribe),
 * copies memory it shared as fabric handles into a new allocation
 * (replace_alloc) and exports it again, and its peers on the node re-import
 * it from it (refetch), as a fabric handle or else an fd; the other shared
 * allocations are re-created at "load" (xdrop). Memory from another node
 * needs the fabric path, NVSNAP_GPUSHARE_FABRIC=1 (the webhook sets it for
 * an engine that spans pods, or for nvsnap.io/gpushare-fabric: "true"): its
 * session exchanges the new handles of every node (--fabric-map). Off that
 * path, "quiesce" refuses a fabric import whose exporter is not on this
 * node. */
static int fabric_path(void)
{
    static int on = -1;
    if (on < 0) {
        const char *e = getenv("NVSNAP_GPUSHARE_FABRIC");
        on = e && !strcmp(e, "1");
    }
    return on;
}

/* Memory shared as fabric handles can also be
 * exported as a POSIX fd: a restored process may not use fabric handles,
 * and its peers re-import it as an fd instead (see refetch). */

static CUresult mem_create(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *p,
                           unsigned long long flags)
{
    CUmemAllocationProp q = *p;
    if (q.requestedHandleTypes & CU_MEM_HANDLE_TYPE_FABRIC)
        q.requestedHandleTypes |= CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    CUresult r = REAL(r_mem_create, "cuMemCreate")(h, size, &q, flags);
    if (r != CUDA_SUCCESS && q.requestedHandleTypes != p->requestedHandleTypes) {
        logf_("cuMemCreate(%zu, loc %d/%d, handles %#x, rdma %d, comp %d) with fds too: %s", size,
              p->location.type, p->location.id, p->requestedHandleTypes, p->allocFlags.gpuDirectRDMACapable,
              p->allocFlags.compressionType, errstr(r));
        r = REAL(r_mem_create, "cuMemCreate")(h, size, p, flags);
    }
    if (r != CUDA_SUCCESS) return r;
    slock(&mu);
    /* A new allocation: the value's old one was freed. */
    rtn_new(*h);
    agen_new(*h);
    for (int x = n_xregs - 1; x >= 0; x--) if (xregs[x].changed == *h) xreg_del(x);
    host_mark(*h, p->location.type == CU_MEM_LOCATION_TYPE_HOST);
    CUmemGenericAllocationHandle v = app_value(*h);
    if (v != *h && RESERVE(swaps, 1)) {  /* as in w_import */
        pthread_mutex_unlock(&mu);
        REAL(r_release, "cuMemRelease")(*h);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (v != *h) PUSH(swaps, ((struct swap){ v, *h, 0, 0 }));  /* reserved above */
    *h = v;
    pthread_mutex_unlock(&mu);
    return r;
}

/* In the memory gate, as w_alloc. */
static CUresult w_mem_create(CUmemGenericAllocationHandle *h, size_t size, const CUmemAllocationProp *p,
                             unsigned long long flags)
{
    NOCANCEL;
    gate_enter(&mgate);
    CUresult r = mem_create(h, size, p, flags);
    gate_exit(&mgate);
    return r;
}

/* ── Multicast (NVLS) ────────────────────────────────────────────────── */

static CUresult w_mc_create(CUmemGenericAllocationHandle *h, const CUmulticastObjectProp *p)
{
    NOCANCEL;
    CUmulticastObjectProp q = *p;
    if (q.handleTypes & CU_MEM_HANDLE_TYPE_FABRIC) q.handleTypes |= CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR;
    CUresult r = REAL(r_mc_create, "cuMulticastCreate")(h, &q);
    if (r != CUDA_SUCCESS && q.handleTypes != p->handleTypes) r = REAL(r_mc_create, "cuMulticastCreate")(h, (q = *p, &q));
    if (r != CUDA_SUCCESS) return r;
    slock(&mu);
    CUmemGenericAllocationHandle v = app_value(*h);
    int lost = RESERVE(mcs, 1);
    if (lost && v != *h) {  /* as in w_import */
        pthread_mutex_unlock(&mu);
        REAL(r_release, "cuMemRelease")(*h);
        return CUDA_ERROR_OUT_OF_MEMORY;
    }
    if (lost) mark_untracked("mcs");  /* the app gets the driver's handle */
    else PUSH(mcs, ((struct mcobj){ .app_h = v, .cur_h = *h, .prop = q, .creator = 1, .key = next_id++ }));
    *h = v;
    pthread_mutex_unlock(&mu);
    return r;
}

/* An import whose exporter was not found is not known to be a multicast
 * object until the app joins or binds it: a fabric handle from another
 * node, or an fd imported before its creator registered the export (seen
 * with vLLM 0.31 at TP=2). Track it as one from then on (mu held). */
static int imp_to_mc(CUmemGenericAllocationHandle h)
{
    int i = find_imp(h);
    if (i < 0 || imps[i].peer) return -1;
    for (int j = 0; j < n_maps; j++)
        if (maps[j].imp == i) return -1;
    /* Not recorded: it stays an import (the caller passes its live handle). */
    if (TRY_PUSH(mcs, ((struct mcobj){ .app_h = imps[i].app_h, .cur_h = imps[i].cur_h, .fab = imps[i].fab,
                                       .fh = imps[i].fh, .uc = imps[i].uc })))
        return -1;
    imps[i].uc.kept = 0;  /* the multicast object's now */
    imps[i].app_h = imps[i].cur_h = 0;  /* no longer an import */
    imps[i].app_released = 1;
    return n_mcs - 1;
}

/* The driver (RM) adds the device under its own locks and, for the last
 * device, sends the team request to the fabric manager without waiting for
 * the answer (map and bind wait for the team). What libcuda does around it
 * is not documented, so the join runs as a call that may wait: without mu,
 * in the memory gate (see "Locking"). Taking an import for a multicast
 * object (imp_to_mc) follows from the app's call, not from its result: it
 * stands if the join fails, as it did before the join ran without mu. */
static CUresult w_mc_add(CUmemGenericAllocationHandle h, CUdevice dev)
{
    NOCANCEL;
    CUmemGenericAllocationHandle app = h;
    gate_enter(&mgate);
    slock(&mu);
    int m = find_mc(h);
    if (m < 0) m = imp_to_mc(h);
    h = m >= 0 ? mcs[m].cur_h : real_h(h);  /* real_h: an import imp_to_mc could not record */
    pthread_mutex_unlock(&mu);
    CUresult r = REAL(r_mc_add, "cuMulticastAddDevice")(h, dev);
    if (r == CUDA_SUCCESS && m >= 0) {
        slock(&mu);
        if ((m = mc_at(m, app, h)) < 0) entry_gone("join", app);
        else if (mcs[m].ndev < MAX_DEV) mcs[m].devs[mcs[m].ndev++] = dev;
        pthread_mutex_unlock(&mu);
    }
    gate_exit(&mgate);
    return r;
}

/* Binds and unbinds of multicast object m run one at a time (mu held;
 * m < 0: an object not tracked, nothing recorded). The driver's order of
 * two of them is then the order of their mcbinds updates: an unbind does
 * not drop a bind of the same range that the driver made after it. Waiting
 * here adds no wait the driver did not have: a bind waits for the object's
 * team (every device joined), and a join takes no bindop. */
static pthread_cond_t bind_cv = PTHREAD_COND_INITIALIZER;
static int bindop_waits;  /* times a bind or unbind waited for another (the host test watches it) */
static void bindop_begin(int m)
{
    if (m < 0) return;
    while (mcs[m].bindop) {
        __atomic_add_fetch(&bindop_waits, 1, __ATOMIC_SEQ_CST);  /* read without mu by the host test */
        pthread_cond_wait(&bind_cv, &mu);
    }
    mcs[m].bindop = 1;
}
static void bindop_end(int m)
{
    if (m < 0) return;
    mcs[m].bindop = 0;
    pthread_cond_broadcast(&bind_cv);
}

/* Binding blocks until every device has joined: not under mu, which the
 * control thread needs to serve the peers' exports. In the memory gate, as
 * every driver call made without mu: "release" must not drop the object
 * under it. mcs entries are never removed, so m stays valid. */
static CUresult mc_bind(CUmemGenericAllocationHandle mch, size_t mcoff, CUmemGenericAllocationHandle memh,
                        size_t memoff, CUdeviceptr addr, size_t size, unsigned long long flags)
{
    gate_enter(&mgate);
    slock(&mu);
    int m = find_mc(mch);
    if (m < 0) m = imp_to_mc(mch);
    mch = m >= 0 ? mcs[m].cur_h : real_h(mch);  /* as in w_mc_add */
    if (memh) memh = own_h(memh);
    unsigned long long id = next_pend++;
    /* An address bind also keeps the multicast object live. */
    if (memh || m >= 0) (void)TRY_PUSH(pends, ((struct pend){ id, 0, memh, -1, m, 0, 1, 0 }));
    bindop_begin(m);
    pthread_mutex_unlock(&mu);
    CUresult r = memh ? REAL(r_mc_bind_mem, "cuMulticastBindMem")(mch, mcoff, memh, memoff, size, flags)
                      : REAL(r_mc_bind_addr, "cuMulticastBindAddr")(mch, mcoff, addr, size, flags);
    int dev = -1;
    if (r == CUDA_SUCCESS && m >= 0 && memh) {
        CUmemAllocationProp p;
        if (CU(cuMemGetAllocationPropertiesFromHandle, &p, memh) == CUDA_SUCCESS) dev = p.location.id;
    } else if (r == CUDA_SUCCESS && m >= 0) {
        CU(cuPointerGetAttribute, &dev, CU_POINTER_ATTRIBUTE_DEVICE_ORDINAL, addr);
    }
    slock(&mu);
    int released = 0;  /* the app released memh while the bind was in the driver (w_release) */
    unsigned long long bagen;
    if (memh || m >= 0) pend_take(id, &released, &bagen);
    if (r == CUDA_SUCCESS && m >= 0)
        PUSH(mcbinds, ((struct mcbind){ .mc = m, .dev = dev, .mcoff = mcoff, .size = size, .flags = flags,
                                        .memh = memh, .memoff = memoff, .addr = addr,
                                        .memh_released = released }));
    if (r != CUDA_SUCCESS) mc_drop_unused(m);
    bindop_end(m);
    pthread_mutex_unlock(&mu);
    gate_exit(&mgate);
    return r;
}

static CUresult w_mc_bind_mem(CUmemGenericAllocationHandle mch, size_t mcoff, CUmemGenericAllocationHandle memh,
                              size_t memoff, size_t size, unsigned long long flags)
{
    NOCANCEL;
    return mc_bind(mch, mcoff, memh, memoff, 0, size, flags);
}

static CUresult w_mc_bind_addr(CUmemGenericAllocationHandle mch, size_t mcoff, CUdeviceptr addr, size_t size,
                               unsigned long long flags)
{
    NOCANCEL;
    return mc_bind(mch, mcoff, 0, 0, addr, size, flags);
}

/* The driver (RM) detaches the memory under its own locks; libcuda's side
 * is not documented (bind and map wait for the object's team), so the
 * unbind runs as a call that may wait: without mu, in the memory gate (see
 * "Locking"), one at a time with the object's binds (bindop_begin).
 * mcbinds entries are found again by their fields. */
static CUresult w_mc_unbind(CUmemGenericAllocationHandle mch, CUdevice dev, size_t mcoff, size_t size)
{
    NOCANCEL;
    CUmemGenericAllocationHandle app = mch;
    gate_enter(&mgate);
    slock(&mu);
    int m = find_mc(mch);
    mch = m >= 0 ? mcs[m].cur_h : real_h(mch);  /* an import imp_to_mc could not record: as in w_mc_add */
    bindop_begin(m);
    pthread_mutex_unlock(&mu);
    CUresult r = REAL(r_mc_unbind, "cuMulticastUnbind")(mch, dev, mcoff, size);
    slock(&mu);
    int k = m;
    if (r == CUDA_SUCCESS && k >= 0 && (k = mc_at(k, app, mch)) < 0) entry_gone("unbind", app);
    for (int i = n_mcbinds - 1; r == CUDA_SUCCESS && k >= 0 && i >= 0; i--)
        if (mcbinds[i].mc == k && mcbinds[i].dev == dev && mcbinds[i].mcoff >= mcoff &&
            mcbinds[i].mcoff < mcoff + size)
            DEL(mcbinds, i);
    mc_drop_unused(m);
    bindop_end(m);
    pthread_mutex_unlock(&mu);
    gate_exit(&mgate);
    return r;
}

/* ── Host memory ─────────────────────────────────────────────────────── */

/* On Grace (driver 580) the driver restores no page-locked host memory
 * (cuMemHostAlloc, cuMemHostRegister: NOT_SUPPORTED). Its contents are
 * ordinary process memory, so "release" unregisters every buffer and
 * "remap" registers it again; the device pointer stays the same. Memory
 * from cuMemHostAlloc is the driver's and cannot be re-registered, so it
 * is allocated here instead (anonymous memory, then registered). */
static __typeof__(&cuMemHostAlloc) r_host_alloc;

static CUresult w_host_alloc(void **pp, size_t size, unsigned flags)
{
    NOCANCEL;
    size_t pg = sysconf(_SC_PAGESIZE), len = (size + pg - 1) / pg * pg;
    void *p = mmap(NULL, len ? len : pg, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return CUDA_ERROR_OUT_OF_MEMORY;
    /* WRITECOMBINED has no register equivalent; it only affects speed. */
    unsigned rf = (flags & CU_MEMHOSTALLOC_PORTABLE ? CU_MEMHOSTREGISTER_PORTABLE : 0) |
                  (flags & CU_MEMHOSTALLOC_DEVICEMAP ? CU_MEMHOSTREGISTER_DEVICEMAP : 0);
    slock(&mu);
    CUresult r = REAL(r_host_reg, "cuMemHostRegister_v2")(p, len ? len : pg, rf);
    int lost = r == CUDA_SUCCESS && TRY_PUSH(hregs, ((struct hreg){ p, len ? len : pg, rf, 1, 0, 0 }));
    if (lost) REAL(r_host_unreg, "cuMemHostUnregister")(p);
    pthread_mutex_unlock(&mu);
    if (r != CUDA_SUCCESS || lost) munmap(p, len ? len : pg);
    /* cuMemFreeHost would not know it as ours: the driver's own instead. */
    if (lost) return REAL(r_host_alloc, "cuMemHostAlloc")(pp, size, flags);
    if (r != CUDA_SUCCESS) return r;
    start_ctl();  /* "release" must reach every process with host memory */
    *pp = p;
    return CUDA_SUCCESS;
}

static CUresult w_alloc_host(void **pp, size_t size) { return w_host_alloc(pp, size, 0); }

static CUresult w_free_host(void *p)
{
    NOCANCEL;
    slock(&mu);
    int i = 0;
    while (i < n_hregs && !(hregs[i].owned && hregs[i].p == p)) i++;
    if (i == n_hregs) {
        pthread_mutex_unlock(&mu);
        return REAL(r_free_host, "cuMemFreeHost")(p);
    }
    struct hreg h = hregs[i];
    DEL(hregs, i);
    CUresult r = REAL(r_host_unreg, "cuMemHostUnregister")(p);
    pthread_mutex_unlock(&mu);
    munmap(h.p, h.size);
    return r;
}

static CUresult w_host_reg(void *p, size_t size, unsigned flags)
{
    NOCANCEL;
    slock(&mu);
    CUresult r = REAL(r_host_reg, "cuMemHostRegister_v2")(p, size, flags);
    if (r == CUDA_SUCCESS) PUSH(hregs, ((struct hreg){ p, size, flags, 0, 0, 0 }));
    pthread_mutex_unlock(&mu);
    if (r == CUDA_SUCCESS) start_ctl();
    return r;
}

static CUresult w_host_unreg(void *p)
{
    NOCANCEL;
    slock(&mu);
    CUresult r = REAL(r_host_unreg, "cuMemHostUnregister")(p);
    if (r == CUDA_SUCCESS)
        for (int i = 0; i < n_hregs; i++)
            if (!hregs[i].owned && hregs[i].p == p) { DEL(hregs, i); break; }
    pthread_mutex_unlock(&mu);
    return r;
}

/* cuCtxEnablePeerAccess gives the current context access to the cuMemAlloc
 * memory of peer's, present and future; ours is cuMem memory, which needs
 * cuMemSetAccess per allocation: grant (or revoke) it here, and on every
 * allocation and re-creation after (valloc_access). Memory opened through
 * CUDA IPC belongs to the opening context, as with the driver's own. */
static __typeof__(&cuCtxEnablePeerAccess) r_peer_on;
static __typeof__(&cuCtxDisablePeerAccess) r_peer_off;

static CUresult peer_access(CUcontext peer, int on)
{
    CUdevice me, owner;
    CUcontext c;
    CUresult r = CU(cuCtxGetDevice, &me);
    if (r != CUDA_SUCCESS || (r = CU(cuCtxPushCurrent, peer)) != CUDA_SUCCESS) return r;
    r = CU(cuCtxGetDevice, &owner);
    CU(cuCtxPopCurrent, &c);
    if (r != CUDA_SUCCESS) return r;
    if (me >= MAX_DEV || owner >= MAX_DEV) {
        logf_("peer access between devices %d and %d: more than %d devices", me, owner, MAX_DEV);
        return CUDA_ERROR_NOT_SUPPORTED;
    }
    CUmemAccessDesc a = rw_on(me);
    if (!on) a.flags = CU_MEM_ACCESS_FLAGS_PROT_NONE;
    slock(&mu);
    peer_acc[owner][me] = on;
    for (int i = 0; r == CUDA_SUCCESS && i < n_vallocs; i++)
        if (vallocs[i].dev == owner && !vallocs[i].dropped)
            r = REAL(r_set_access, "cuMemSetAccess")(vallocs[i].va, vallocs[i].size, &a, 1);
    for (int i = 0; r == CUDA_SUCCESS && i < n_maps; i++) {
        struct map *m = &maps[i];
        if (!m->ipc || m->acc[0].location.id != owner) continue;
        acc_merge(m, &a, 1);
        if (!imps[m->imp].released) r = REAL(r_set_access, "cuMemSetAccess")(m->va, m->size, &a, 1);
    }
    pthread_mutex_unlock(&mu);
    if (r != CUDA_SUCCESS) logf_("peer access %d -> %d: cuMemSetAccess: %s", me, owner, errstr(r));
    return r;
}

static CUresult w_peer_on(CUcontext peer, unsigned flags)
{
    NOCANCEL;
    CUresult r = REAL(r_peer_on, "cuCtxEnablePeerAccess")(peer, flags);
    return r == CUDA_SUCCESS ? peer_access(peer, 1) : r;
}

static CUresult w_peer_off(CUcontext peer)
{
    NOCANCEL;
    CUresult r = REAL(r_peer_off, "cuCtxDisablePeerAccess")(peer);
    return r == CUDA_SUCCESS ? peer_access(peer, 0) : r;
}

/* Gated launches. Each has a default-stream and a per-thread-stream
 * (_ptsz) entry point, which cuGetProcAddress returns under one name. */
#define GATED_G(g, name, params, args) \
    static CUresult (*r_##name) params, (*r_##name##_ptsz) params; \
    static CUresult w_##name params \
    { NOCANCEL; gate_enter(&g); CUresult r_ = REAL(r_##name, #name) args; gate_exit(&g); return r_; } \
    static CUresult w_##name##_ptsz params \
    { NOCANCEL; gate_enter(&g); CUresult r_ = REAL(r_##name##_ptsz, #name "_ptsz") args; gate_exit(&g); return r_; }
#define GATED(name, params, args) GATED_G(lgate, name, params, args)
#define GATED_M(name, params, args) GATED_G(mgate, name, params, args)

GATED(cuLaunchKernel, (CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by,
      unsigned bz, unsigned sh, CUstream st, void **p, void **x), (f, gx, gy, gz, bx, by, bz, sh, st, p, x))
GATED(cuLaunchKernelEx, (const CUlaunchConfig *c, CUfunction f, void **p, void **x), (c, f, p, x))
GATED(cuLaunchCooperativeKernel, (CUfunction f, unsigned gx, unsigned gy, unsigned gz, unsigned bx,
      unsigned by, unsigned bz, unsigned sh, CUstream st, void **p), (f, gx, gy, gz, bx, by, bz, sh, st, p))
GATED(cuGraphLaunch, (CUgraphExec g, CUstream st), (g, st))

/* Copies, memsets and stream memory operations wait in the memory gate: an
 * app thread past the drain must not touch memory "release" is freeing. The
 * synchronous ones have a per-thread-default-stream (_ptds) entry point. */
#define GATED_DS(name, params, args) \
    static CUresult (*r_##name) params, (*r_##name##_ptds) params; \
    static CUresult w_##name params \
    { NOCANCEL; gate_enter(&mgate); CUresult r_ = REAL(r_##name, #name) args; gate_exit(&mgate); return r_; } \
    static CUresult w_##name##_ptds params \
    { NOCANCEL; gate_enter(&mgate); CUresult r_ = REAL(r_##name##_ptds, #name "_ptds") args; gate_exit(&mgate); return r_; }

GATED_DS(cuMemcpy, (CUdeviceptr d, CUdeviceptr s, size_t n), (d, s, n))
GATED_DS(cuMemcpyPeer, (CUdeviceptr d, CUcontext dc, CUdeviceptr s, CUcontext sc, size_t n), (d, dc, s, sc, n))
GATED_DS(cuMemcpyHtoD_v2, (CUdeviceptr d, const void *s, size_t n), (d, s, n))
GATED_DS(cuMemcpyDtoH_v2, (void *d, CUdeviceptr s, size_t n), (d, s, n))
GATED_DS(cuMemcpyDtoD_v2, (CUdeviceptr d, CUdeviceptr s, size_t n), (d, s, n))
GATED_DS(cuMemcpy2D_v2, (const CUDA_MEMCPY2D *c), (c))
GATED_DS(cuMemcpy2DUnaligned_v2, (const CUDA_MEMCPY2D *c), (c))
GATED_DS(cuMemcpy3D_v2, (const CUDA_MEMCPY3D *c), (c))
GATED_DS(cuMemcpy3DPeer, (const CUDA_MEMCPY3D_PEER *c), (c))
GATED_DS(cuMemsetD8_v2, (CUdeviceptr d, unsigned char v, size_t n), (d, v, n))
GATED_DS(cuMemsetD16_v2, (CUdeviceptr d, unsigned short v, size_t n), (d, v, n))
GATED_DS(cuMemsetD32_v2, (CUdeviceptr d, unsigned int v, size_t n), (d, v, n))
GATED_DS(cuMemsetD2D8_v2, (CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h), (d, p, v, w, h))
GATED_DS(cuMemsetD2D16_v2, (CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h), (d, p, v, w, h))
GATED_DS(cuMemsetD2D32_v2, (CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h), (d, p, v, w, h))
GATED_M(cuMemcpyAsync, (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpyPeerAsync, (CUdeviceptr d, CUcontext dc, CUdeviceptr s, CUcontext sc, size_t n, CUstream st),
      (d, dc, s, sc, n, st))
GATED_M(cuMemcpyHtoDAsync_v2, (CUdeviceptr d, const void *s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpyDtoHAsync_v2, (void *d, CUdeviceptr s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpyDtoDAsync_v2, (CUdeviceptr d, CUdeviceptr s, size_t n, CUstream st), (d, s, n, st))
GATED_M(cuMemcpy2DAsync_v2, (const CUDA_MEMCPY2D *c, CUstream st), (c, st))
GATED_M(cuMemcpy3DAsync_v2, (const CUDA_MEMCPY3D *c, CUstream st), (c, st))
GATED_M(cuMemcpy3DPeerAsync, (const CUDA_MEMCPY3D_PEER *c, CUstream st), (c, st))
GATED_M(cuMemsetD8Async, (CUdeviceptr d, unsigned char v, size_t n, CUstream st), (d, v, n, st))
GATED_M(cuMemsetD16Async, (CUdeviceptr d, unsigned short v, size_t n, CUstream st), (d, v, n, st))
GATED_M(cuMemsetD32Async, (CUdeviceptr d, unsigned int v, size_t n, CUstream st), (d, v, n, st))
GATED_M(cuMemsetD2D8Async, (CUdeviceptr d, size_t p, unsigned char v, size_t w, size_t h, CUstream st),
      (d, p, v, w, h, st))
GATED_M(cuMemsetD2D16Async, (CUdeviceptr d, size_t p, unsigned short v, size_t w, size_t h, CUstream st),
      (d, p, v, w, h, st))
GATED_M(cuMemsetD2D32Async, (CUdeviceptr d, size_t p, unsigned int v, size_t w, size_t h, CUstream st),
      (d, p, v, w, h, st))
GATED_M(cuStreamWriteValue32_v2, (CUstream st, CUdeviceptr a, cuuint32_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamWriteValue64_v2, (CUstream st, CUdeviceptr a, cuuint64_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamWaitValue32_v2, (CUstream st, CUdeviceptr a, cuuint32_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamWaitValue64_v2, (CUstream st, CUdeviceptr a, cuuint64_t v, unsigned f), (st, a, v, f))
GATED_M(cuStreamBatchMemOp_v2, (CUstream st, unsigned n, CUstreamBatchMemOpParams *p, unsigned f), (st, n, p, f))
GATED_M(cuLaunchHostFunc, (CUstream st, CUhostFn fn, void *u), (st, fn, u))
/* Batched copies (vLLM's KV block copies), managed-memory prefetches and
 * stream-ordered allocations (flashinfer's top-k, PyTorch's cudaMallocAsync
 * backend). cuda.h maps cuMemcpyBatchAsync and cuMemPrefetchAsync to _v2:
 * GATED_G keeps the names of the CUDA 12 versions unexpanded. */
GATED_G(mgate, cuMemcpyBatchAsync, (CUdeviceptr *d, CUdeviceptr *s, size_t *n, size_t c, CUmemcpyAttributes *a,
        size_t *ai, size_t na, size_t *fail, CUstream st), (d, s, n, c, a, ai, na, fail, st))
GATED_M(cuMemcpyBatchAsync_v2, (CUdeviceptr *d, CUdeviceptr *s, size_t *n, size_t c, CUmemcpyAttributes *a,
        size_t *ai, size_t na, CUstream st), (d, s, n, c, a, ai, na, st))
GATED_G(mgate, cuMemPrefetchAsync, (CUdeviceptr p, size_t n, CUdevice dev, CUstream st), (p, n, dev, st))
GATED_M(cuMemPrefetchAsync_v2, (CUdeviceptr p, size_t n, CUmemLocation l, unsigned f, CUstream st), (p, n, l, f, st))
GATED_M(cuMemAllocAsync, (CUdeviceptr *p, size_t n, CUstream st), (p, n, st))
GATED_M(cuMemAllocFromPoolAsync, (CUdeviceptr *p, size_t n, CUmemoryPool pool, CUstream st), (p, n, pool, st))
GATED_M(cuMemFreeAsync, (CUdeviceptr p, CUstream st), (p, st))

static void *wrapper_for(const char *name, void *real, int ver, cuuint64_t flags);

/* A process that uses the GPU but allocates nothing itself (vLLM's engine
 * core at TP > 1: its workers own the GPU memory) still needs a control
 * socket for "nixl", which runs in its Python. Every CUDA user looks up
 * driver entry points first. Only with NVSNAP_GPUSHARE_CTL_ON_CUDA_USE=1
 * (set for workloads opted in to nixl): with a socket, such a process takes
 * part in every suspend (hold, quiesce, release, load), where it is
 * otherwise skipped. */
static void ctl_on_cuda_use(void)
{
    static pid_t tried;  /* once per process: a failure is logged once */
    static int on = -1;
    if (on < 0) { const char *e = getenv("NVSNAP_GPUSHARE_CTL_ON_CUDA_USE"); on = e && *e == '1'; }
    pid_t me = getpid();
    if (on && __atomic_exchange_n(&tried, me, __ATOMIC_RELAXED) != me) start_ctl();
}

static CUresult w_gpa2(const char *sym, void **pfn, int ver, cuuint64_t flags,
                       CUdriverProcAddressQueryResult *st)
{
    NOCANCEL;
    CUresult r = REAL(r_gpa2, "cuGetProcAddress_v2")(sym, pfn, ver, flags, st);
    if (r == CUDA_SUCCESS && *pfn) *pfn = wrapper_for(sym, *pfn, ver, flags);
    ctl_on_cuda_use();
    return r;
}

static CUresult w_gpa1(const char *sym, void **pfn, int ver, cuuint64_t flags)
{
    NOCANCEL;
    CUresult r = REAL(r_gpa1, "cuGetProcAddress")(sym, pfn, ver, flags);
    if (r == CUDA_SUCCESS && *pfn) *pfn = wrapper_for(sym, *pfn, ver, flags);
    ctl_on_cuda_use();
    return r;
}

static const struct { const char *name; void *wrapper; void **real; } hooks[] = {
    { "cuMemMap", w_map, (void **)&r_map },
    { "cuMemUnmap", w_unmap, (void **)&r_unmap },
    { "cuMemRelease", w_release, (void **)&r_release },
    { "cuMemSetAccess", w_set_access, (void **)&r_set_access },
    { "cuMemImportFromShareableHandle", w_import, (void **)&r_import },
    { "cuMemExportToShareableHandle", w_export, (void **)&r_export },
    { "cuGetProcAddress_v2", w_gpa2, (void **)&r_gpa2 },
    { "cuGetProcAddress", w_gpa1, (void **)&r_gpa1 },
    { "cuMemRetainAllocationHandle", w_retain, (void **)&r_retain },
    { "cuMemGetAllocationPropertiesFromHandle", w_props, (void **)&r_props },
    { "cuMemAlloc_v2", w_alloc, (void **)&r_alloc },
    { "cuMemFree_v2", w_free, (void **)&r_free },
    { "cuIpcGetMemHandle", w_ipc_get, (void **)&r_ipc_get },
    { "cuIpcOpenMemHandle_v2", w_ipc_open, (void **)&r_ipc_open },
    { "cuIpcCloseMemHandle", w_ipc_close, (void **)&r_ipc_close },
    { "cuMemHostAlloc", w_host_alloc, (void **)&r_host_alloc },
    { "cuMemAllocHost_v2", w_alloc_host, (void **)&r_alloc_host },
    { "cuMemFreeHost", w_free_host, (void **)&r_free_host },
    { "cuMemHostRegister_v2", w_host_reg, (void **)&r_host_reg },
    { "cuMemHostUnregister", w_host_unreg, (void **)&r_host_unreg },
    { "cuMemCreate", w_mem_create, (void **)&r_mem_create },
    { "cuMulticastCreate", w_mc_create, (void **)&r_mc_create },
    { "cuMulticastAddDevice", w_mc_add, (void **)&r_mc_add },
    { "cuMulticastBindMem", w_mc_bind_mem, (void **)&r_mc_bind_mem },
    { "cuMulticastBindAddr", w_mc_bind_addr, (void **)&r_mc_bind_addr },
    { "cuMulticastUnbind", w_mc_unbind, (void **)&r_mc_unbind },
    { "cuCtxEnablePeerAccess", w_peer_on, (void **)&r_peer_on },
    { "cuCtxDisablePeerAccess", w_peer_off, (void **)&r_peer_off },
#define G(name) { #name, w_##name, (void **)&r_##name }, { #name "_ptsz", w_##name##_ptsz, (void **)&r_##name##_ptsz }
#define GD(name) { #name, w_##name, (void **)&r_##name }, { #name "_ptds", w_##name##_ptds, (void **)&r_##name##_ptds }
    G(cuLaunchKernel), G(cuLaunchKernelEx), G(cuLaunchCooperativeKernel), G(cuGraphLaunch),
    GD(cuMemcpy), GD(cuMemcpyPeer), GD(cuMemcpyHtoD_v2), GD(cuMemcpyDtoH_v2), GD(cuMemcpyDtoD_v2),
    GD(cuMemcpy2D_v2), GD(cuMemcpy2DUnaligned_v2), GD(cuMemcpy3D_v2), GD(cuMemcpy3DPeer),
    GD(cuMemsetD8_v2), GD(cuMemsetD16_v2), GD(cuMemsetD32_v2),
    GD(cuMemsetD2D8_v2), GD(cuMemsetD2D16_v2), GD(cuMemsetD2D32_v2),
    G(cuMemcpyAsync), G(cuMemcpyPeerAsync), G(cuMemcpyHtoDAsync_v2), G(cuMemcpyDtoHAsync_v2),
    G(cuMemcpyDtoDAsync_v2), G(cuMemcpy2DAsync_v2), G(cuMemcpy3DAsync_v2), G(cuMemcpy3DPeerAsync),
    G(cuMemsetD8Async), G(cuMemsetD16Async), G(cuMemsetD32Async),
    G(cuMemsetD2D8Async), G(cuMemsetD2D16Async), G(cuMemsetD2D32Async),
    G(cuStreamWriteValue32_v2), G(cuStreamWriteValue64_v2), G(cuStreamWaitValue32_v2),
    G(cuStreamWaitValue64_v2), G(cuStreamBatchMemOp_v2), G(cuLaunchHostFunc),
    G(cuMemcpyBatchAsync), G(cuMemcpyBatchAsync_v2), G(cuMemPrefetchAsync), G(cuMemPrefetchAsync_v2),
    G(cuMemAllocAsync), G(cuMemAllocFromPoolAsync), G(cuMemFreeAsync),
#undef GD
#undef G
};

static void *bind_hook(size_t i, void *real)
{
    if (real == hooks[i].wrapper) return real;
    if (!*hooks[i].real) *hooks[i].real = real;
    return hooks[i].wrapper;
}

/* Entry points whose unversioned name means another function, with other
 * parameters, from a CUDA version on (cudaTypedefs.h): CUDA 13 dropped
 * cuMemcpyBatchAsync's failIdx; 12.2 gave cuMemPrefetchAsync a location. */
static const struct { const char *name; int ver; } v2_from[] = {
    { "cuMemcpyBatchAsync", 13000 },
    { "cuMemPrefetchAsync", 12020 },
};

static int hook_named(const char *name)
{
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); i++)
        if (!strcmp(hooks[i].name, name)) return i;
    return -1;
}

/* cuGetProcAddress takes unversioned names and returns the current
 * version ("cuMemAlloc" → cuMemAlloc_v2), or the _ptsz/_ptds variant for
 * per-thread default streams: match the hook by the function returned.
 * A function at an address no hooked name exports gets the hook of what
 * the lookup asked for (ver, flags; ver 0: dlsym, the exact name): never
 * the exact name's by default, whose parameters may differ. */
static void *wrapper_for(const char *name, void *real, int ver, cuuint64_t flags)
{
    size_t len = strlen(name);
    int exact = -1;
    for (size_t i = 0; i < sizeof(hooks) / sizeof(hooks[0]); i++) {
        if (strncmp(hooks[i].name, name, len)) continue;
        const char *suf = hooks[i].name + len;
        if (!*suf) exact = i;
        else if ((!strcmp(suf, "_v2") || !strcmp(suf, "_ptsz") || !strcmp(suf, "_ptds") ||
                  !strcmp(suf, "_v2_ptsz") || !strcmp(suf, "_v2_ptds")) && real == cuda_sym(hooks[i].name))
            return bind_hook(i, real);
    }
    if (!ver || real == cuda_sym(name)) return exact >= 0 ? bind_hook(exact, real) : real;
    /* The version: _v2 where the name changed meaning at ver, or where only
     * a _v2 is hooked ("cuMemcpyHtoD" has meant cuMemcpyHtoD_v2 since CUDA
     * 3.2); then the per-thread variant if asked for. */
    int v2 = exact < 0;
    for (size_t i = 0; i < sizeof(v2_from) / sizeof(v2_from[0]); i++)
        if (!strcmp(name, v2_from[i].name) && ver >= v2_from[i].ver) v2 = 1;
    int pt = !!(flags & CU_GET_PROC_ADDRESS_PER_THREAD_DEFAULT_STREAM), k = -1;
    char want[96];
    for (int j = 0; k < 0 && j < (pt ? 2 : 1); j++) {
        snprintf(want, sizeof(want), "%s%s%s", name, v2 ? "_v2" : "", !pt ? "" : j ? "_ptds" : "_ptsz");
        k = hook_named(want);
    }
    if (k >= 0) return bind_hook(k, real);
    snprintf(want, sizeof(want), "%s_v2", name);
    if (exact >= 0 || hook_named(want) >= 0)  /* hooked, but not that version or stream */
        logf_("%s (CUDA %d, flags %#llx): no wrapper for that version; not gated", name, ver,
              (unsigned long long)flags);
    return real;
}

/* Exported entry points: direct callers (linked against libcuda) and
 * dlsym() lookups reach the wrappers through these. */
#define EXPORT(ret, sym, wrapper, params, args) \
    ret sym##_export params __asm__(#sym) __attribute__((visibility("default"))); \
    ret sym##_export params { return wrapper args; }

EXPORT(CUresult, cuMemMap, w_map, (CUdeviceptr va, size_t s, size_t o, CUmemGenericAllocationHandle h, unsigned long long f), (va, s, o, h, f))
EXPORT(CUresult, cuMemUnmap, w_unmap, (CUdeviceptr va, size_t s), (va, s))
EXPORT(CUresult, cuMemRelease, w_release, (CUmemGenericAllocationHandle h), (h))
EXPORT(CUresult, cuMemSetAccess, w_set_access, (CUdeviceptr va, size_t s, const CUmemAccessDesc *d, size_t n), (va, s, d, n))
EXPORT(CUresult, cuMemImportFromShareableHandle, w_import, (CUmemGenericAllocationHandle *h, void *os, CUmemAllocationHandleType t), (h, os, t))
EXPORT(CUresult, cuMemExportToShareableHandle, w_export, (void *sh, CUmemGenericAllocationHandle h, CUmemAllocationHandleType t, unsigned long long f), (sh, h, t, f))
EXPORT(CUresult, cuMemRetainAllocationHandle, w_retain, (CUmemGenericAllocationHandle *h, void *a), (h, a))
EXPORT(CUresult, cuMemGetAllocationPropertiesFromHandle, w_props, (CUmemAllocationProp *p, CUmemGenericAllocationHandle h), (p, h))
/* Its own caller: UCX links libcuda and calls this one (see w_alloc_at). */
CUresult cuMemAlloc_v2_export(CUdeviceptr *p, size_t s) __asm__("cuMemAlloc_v2") __attribute__((visibility("default")));
CUresult cuMemAlloc_v2_export(CUdeviceptr *p, size_t s) { return w_alloc_at(p, s, __builtin_return_address(0)); }
EXPORT(CUresult, cuMemFree_v2, w_free, (CUdeviceptr p), (p))
EXPORT(CUresult, cuIpcGetMemHandle, w_ipc_get, (CUipcMemHandle *h, CUdeviceptr p), (h, p))
EXPORT(CUresult, cuIpcOpenMemHandle_v2, w_ipc_open, (CUdeviceptr *p, CUipcMemHandle h, unsigned f), (p, h, f))
EXPORT(CUresult, cuIpcCloseMemHandle, w_ipc_close, (CUdeviceptr p), (p))
EXPORT(CUresult, cuMemHostAlloc, w_host_alloc, (void **p, size_t s, unsigned f), (p, s, f))
EXPORT(CUresult, cuMemAllocHost_v2, w_alloc_host, (void **p, size_t s), (p, s))
EXPORT(CUresult, cuMemFreeHost, w_free_host, (void *p), (p))
EXPORT(CUresult, cuMemHostRegister_v2, w_host_reg, (void *p, size_t s, unsigned f), (p, s, f))
EXPORT(CUresult, cuMemHostUnregister, w_host_unreg, (void *p), (p))
EXPORT(CUresult, cuMemCreate, w_mem_create, (CUmemGenericAllocationHandle *h, size_t s, const CUmemAllocationProp *p, unsigned long long f), (h, s, p, f))
EXPORT(CUresult, cuMulticastCreate, w_mc_create, (CUmemGenericAllocationHandle *h, const CUmulticastObjectProp *p), (h, p))
EXPORT(CUresult, cuMulticastAddDevice, w_mc_add, (CUmemGenericAllocationHandle h, CUdevice d), (h, d))
EXPORT(CUresult, cuMulticastBindMem, w_mc_bind_mem, (CUmemGenericAllocationHandle mh, size_t mo, CUmemGenericAllocationHandle h, size_t o, size_t s, unsigned long long f), (mh, mo, h, o, s, f))
EXPORT(CUresult, cuMulticastBindAddr, w_mc_bind_addr, (CUmemGenericAllocationHandle mh, size_t mo, CUdeviceptr p, size_t s, unsigned long long f), (mh, mo, p, s, f))
EXPORT(CUresult, cuMulticastUnbind, w_mc_unbind, (CUmemGenericAllocationHandle mh, CUdevice d, size_t mo, size_t s), (mh, d, mo, s))
EXPORT(CUresult, cuCtxEnablePeerAccess, w_peer_on, (CUcontext c, unsigned f), (c, f))
EXPORT(CUresult, cuCtxDisablePeerAccess, w_peer_off, (CUcontext c), (c))
EXPORT(CUresult, cuGetProcAddress_v2, w_gpa2, (const char *s, void **p, int v, cuuint64_t f, CUdriverProcAddressQueryResult *q), (s, p, v, f, q))

static void *nccl_sym(void *handle, const char *name, void *real);
static void nccl_miss(void *handle, const char *name);

/* dlsym's lookups that it wraps (dlsym_nccl takes locks; dlsym_cu does
 * not today): under NOCANCEL, which dlsym itself cannot start with (its last lookup is a tail call, which
 * the cleanup NOCANCEL runs on return would prevent). */
static void *dlsym_cu(void *handle, const char *name, dlsym_fn next)
{
    NOCANCEL;
    void *real = next(handle, name);
    return real ? wrapper_for(name, real, 0, 0) : NULL;
}
static void *dlsym_nccl(void *handle, const char *name, dlsym_fn next)
{
    NOCANCEL;
    void *real = next(handle, name);
    if (!real) nccl_miss(handle, name);
    return real ? nccl_sym(handle, name, real) : NULL;
}

/* glibc resolves RTLD_NEXT relative to the object that calls its dlsym, so
 * that lookup is a tail call (-O2; musttail where the compiler has it): our
 * caller's, not ours. A library after this one asking for the next
 * definition of a function it interposes would otherwise get its own back.
 * It is not wrapped: callers linking the driver reach the exports above,
 * and an interposer after this library wants the driver's. dlsym takes no
 * lock itself: what it wraps is in dlsym_cu and dlsym_nccl. */
void *dlsym(void *handle, const char *name)
{
    dlsym_fn next = real_dlsym();
    if (handle != RTLD_NEXT && name[0] == 'c' && name[1] == 'u') return dlsym_cu(handle, name, next);
    /* NCCL's plugin tables, and the DEVX functions its DOCA layer looks up
     * in libmlx5 (nvsnap_rdma_users.c). Only from a handle: the default
     * scope is the caller's. */
    /* UCX's GPU-device API from a plugin's own UCX copy (see ucx_dev_sym). */
    if (handle != RTLD_NEXT && handle != RTLD_DEFAULT && !strncmp(name, "ucp_device_", 11)) {
        void *real = next(handle, name);
        return real ? ucx_dev_sym(name, real) : NULL;
    }
    if (handle != RTLD_NEXT && handle != RTLD_DEFAULT &&
        (!strncmp(name, "nccl", 4) || !strncmp(name, "mlx5dv_devx_obj_", 16)))
        return dlsym_nccl(handle, name, next);
#if __has_attribute(musttail)
    __attribute__((musttail))
#endif
    return next(handle, name);
}

/* ── NCCL's verbs library ─────────────────────────────────────────────
 * NCCL dlopens "libibverbs.so", then "libibverbs.so.1", by name, unless
 * NCCL_IBVERBS_LIB (2.30.7 and later: from the env, else from
 * NCCL_CONF_FILE) names a library it loads first. The shim never sets that
 * variable: which verbs NCCL loads is NCCL's choice. The webhook names
 * libnvsnap_ibv.so in NVSNAP_IBV_LIB; NCCL's dlopen of either default name
 * then gets that library, wrapping the copy NCCL's own search path finds
 * (load_as), as NCCL would have loaded it. Any other library NCCL loads (a
 * vendor provider, by any name or path) is left alone: its RDMA devices
 * stay outside libnvsnap_ibv, and "quiesce" refuses the capture.
 *
 * Only NCCL's: the dlopen comes from code in an object that defines
 * ncclGetVersion. libnvsnap_ibv exports only the verbs NCCL looks up, at
 * the versions NCCL asks for (nvsnap_ibv.map); another user (PyTorch's
 * TensorPipe looks up ibv_create_srq) would lose its RDMA, and the
 * library's own dlopen of the real verbs would get itself back. Only a
 * local load: a global one would hand its verbs to every library loaded
 * after it (UCX). A library that links libibverbs (DT_NEEDED: UCX's
 * libuct_ib, an NCCL net plugin) is loaded by ld.so, not by dlopen, and
 * keeps the real verbs; its devices are its own files.
 *
 * Fails open: when the library cannot be loaded, the call goes on as NCCL
 * made it, and NCCL gets the system's verbs ("quiesce" refuses, as
 * without this). Takes no state lock (mu) and makes no driver call. */
typedef void *(*dlopen_fn)(const char *, int);
static dlopen_fn glibc_dlopen_fn, next_dlopen_fn;

/* glibc's dlopen, for this library's own loads and lookups: a dlopen
 * interposer after this library does not see them. */
static dlopen_fn glibc_dlopen(void)
{
    dlopen_fn f = __atomic_load_n(&glibc_dlopen_fn, __ATOMIC_ACQUIRE);
    if (f) return f;
    f = (dlopen_fn)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.34");
    if (!f) f = (dlopen_fn)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.2.5");  /* x86_64 */
    if (!f) f = (dlopen_fn)dlvsym(RTLD_NEXT, "dlopen", "GLIBC_2.17");   /* aarch64 */
    dlsym_fn d = f ? NULL : real_dlsym();
    if (d) f = (dlopen_fn)d(RTLD_NEXT, "dlopen");
    if (f) __atomic_store_n(&glibc_dlopen_fn, f, __ATOMIC_RELEASE);
    return f;
}

/* The next dlopen after this library, for the calls it hands on: looked up
 * unversioned, as the program's own call was bound, so a preload after this
 * one that hooks dlopen without a version still gets every call (dlvsym's
 * GLIBC_2.34 skips such a definition and goes straight to glibc's).
 * noinline: dlopen below must make no indirect call but its tail call. */
static __attribute__((noinline)) dlopen_fn next_dlopen(void)
{
    dlopen_fn f = __atomic_load_n(&next_dlopen_fn, __ATOMIC_ACQUIRE);
    if (f) return f;
    dlsym_fn d = real_dlsym();
    f = d ? (dlopen_fn)d(RTLD_NEXT, "dlopen") : NULL;
    if (!f) f = glibc_dlopen();
    if (f) __atomic_store_n(&next_dlopen_fn, f, __ATOMIC_RELEASE);
    return f;
}

/* A dlopen handle for the object with the code at addr, if that object
 * defines ncclGetVersion itself (not only through a library it links);
 * NULL otherwise. Release it with dlclose. The handle comes from dlopen
 * (RTLD_NOLOAD; the main program's from dlopen(NULL)), never the object's
 * link_map: ld.so builds no search list for one it loaded at startup
 * (DT_NEEDED), and dlsym on that link_map crashes. */
static void *nccl_object(const void *addr)
{
    Dl_info ci, si;
    struct link_map *lm = NULL;
    dlopen_fn g = glibc_dlopen();
    if (!g || !dladdr1(addr, &ci, (void **)&lm, RTLD_DL_LINKMAP) || !lm) return NULL;
    void *h = g(lm->l_name && *lm->l_name ? lm->l_name : NULL, RTLD_LAZY | RTLD_NOLOAD);
    if (!h) return NULL;
    void *s = real_dlsym()(h, "ncclGetVersion");
    if (s && dladdr(s, &si) && si.dli_fbase == ci.dli_fbase) return h;
    dlclose(h);
    return NULL;
}

/* The library name as the object h would load it: from h's own search path
 * first (DT_RPATH, LD_LIBRARY_PATH, DT_RUNPATH, in the order ld.so searches
 * them; dlinfo lists them), then from the cache and the system directories,
 * as any caller. A plain dlopen here searches this library's path and can
 * load another copy: the distro's verbs over NCCL's private one. */
static void *load_as(void *h, const char *name)
{
    dlopen_fn g = glibc_dlopen();
    if (!g) return NULL;
    Dl_serinfo sz;
    if (!strchr(name, '/') && !dlinfo(h, RTLD_DI_SERINFOSIZE, &sz) && sz.dls_size >= sizeof(Dl_serinfo)) {
        Dl_serinfo *si = malloc(sz.dls_size);
        if (si) {
            si->dls_size = sz.dls_size;
            si->dls_cnt = sz.dls_cnt;
            if (!dlinfo(h, RTLD_DI_SERINFO, si))
                for (unsigned i = 0; i < si->dls_cnt; i++) {
                    char p[4096];
                    if (si->dls_serpath[i].dls_flags & LA_SER_DEFAULT) continue;  /* after the cache */
                    if (snprintf(p, sizeof(p), "%s/%s", si->dls_serpath[i].dls_name, name) >= (int)sizeof(p) ||
                        access(p, F_OK))
                        continue;
                    void *r = g(p, RTLD_NOW | RTLD_LOCAL);
                    if (r) { free(si); return r; }  /* else on, as ld.so skips a file it cannot load */
                }
            free(si);
        }
    }
    return g(name, RTLD_NOW | RTLD_LOCAL);
}

/* libnvsnap_ibv for NCCL's dlopen of the system's verbs (file, mode), from
 * code at caller; NULL to leave the call as it was. */
static __attribute__((noinline)) void *ibv_redirect(const char *file, int mode, const void *caller)
{
    if (!file || (strcmp(file, "libibverbs.so") && strcmp(file, "libibverbs.so.1")) ||
        (mode & (RTLD_NOLOAD | RTLD_GLOBAL)))
        return NULL;
    /* A path only (the webhook sets one): a bare name would be searched
     * from this library's RUNPATH, not NCCL's, and could load another file.
     * NCCL_IBVERBS_LIB naming it (the annotation "true", for an NCCL
     * before 2.30.7) counts too. */
    const char *lib = getenv("NVSNAP_IBV_LIB");
    if (!lib || !*lib) lib = getenv("NCCL_IBVERBS_LIB");
    const char *base = lib ? strrchr(lib, '/') : NULL;
    if (!base || strcmp(base + 1, "libnvsnap_ibv.so")) return NULL;
    void *nccl = nccl_object(caller);
    dlopen_fn next = next_dlopen(), g = glibc_dlopen();
    if (!nccl || !next || !g) {
        if (nccl) dlclose(nccl);
        return NULL;
    }
    /* libnvsnap_ibv loads the real verbs by name from its own search path
     * (no RUNPATH; nvsnap_ibv.c load_real). Load the copy NCCL would have
     * loaded first: a loaded soname is matched before any path is searched,
     * so libnvsnap_ibv gets it; kept for libnvsnap_ibv when it loads,
     * released when it does not, so NCCL's own call then finds what it
     * would have. By the name NCCL asked for (file), never another: an
     * earlier directory may hold only libibverbs.so.1, and loading that
     * name would hand NCCL, and every later caller of the soname, another
     * provider than without this library. */
    const char *real = getenv("NVSNAP_IBV_REAL_LIB");
    int named = real && *real;
    if (!named) real = "libibverbs.so.1";
    void *backend = load_as(nccl, named ? real : file);
    const char *err = backend ? NULL : dlerror();
    if (!backend) {
        logf_("NCCL's dlopen of %s: %s cannot load the real verbs (%s); NCCL keeps the system's verbs", file, lib,
              err ? err : "?");
        dlclose(nccl);
        return NULL;
    }
    dlclose(nccl);
    /* What libnvsnap_ibv's own dlopen of that name will get (its search
     * path is this library's): if not the copy NCCL's path found, it would
     * wrap other verbs than NCCL would have used. */
    void *same = g(real, RTLD_LAZY | RTLD_NOLOAD);
    if (same) dlclose(same);
    if (same != backend) {
        logf_("NCCL's dlopen of %s: %s cannot load the real verbs NCCL's search path finds (%s); NCCL keeps the "
              "system's verbs", file, lib, real);
        dlclose(backend);
        return NULL;
    }
    void *h = next(lib, mode);
    if (h) {
        logf_("NCCL's dlopen of %s: loaded %s", file, lib);
        return h;
    }
    logf_("NCCL's dlopen of %s: cannot load %s (%s); NCCL keeps the system's verbs", file, lib, dlerror());
    dlclose(backend);
    return NULL;
}

/* glibc's dlopen searches the caller's RUNPATH and namespace, so the call
 * it is left to is a tail call (as dlsym above): the caller's, not ours. */
void *dlopen(const char *file, int mode)
{
    void *h = ibv_redirect(file, mode, __builtin_return_address(0));
    if (h) return h;
#if __has_attribute(musttail)
    __attribute__((musttail))
#endif
    return next_dlopen()(file, mode);
}

/* What holds RDMA outside libnvsnap_ibv, and NCCL's GIN and net plugins
 * (one translation unit with this file). */
#include "nvsnap_rdma_users.c"

/* UCX release and rebuild (one translation unit with this file). */
#include "nvsnap_ucx.c"

/* RESERVE can have moved a table without publishing its new address
 * when another thread forks. Even a vector of length zero can then
 * point to retired storage. Drop all tables together, including those
 * that refer to others by index. No parent CUDA context, keeper slot
 * or checkpoint worker can be used by this child. */
static void forget_parent_tables(void)
{
#define DETACH(v) do { v = NULL; n_##v = cap_##v = 0; } while (0)
    DETACH(imps); DETACH(hgens); DETACH(maps); DETACH(lmaps); DETACH(rets); DETACH(rtns);
    DETACH(hostcs); DETACH(swaps); DETACH(vfrees); DETACH(vallocs);
    DETACH(exps); DETACH(fexps); DETACH(pubs); DETACH(fmap); DETACH(xregs); DETACH(hregs);
    DETACH(mcs); DETACH(mcbinds); DETACH(mcmaps); DETACH(xdrops); DETACH(xpeers); DETACH(xanys);
    DETACH(pends); DETACH(vops); DETACH(krefs); DETACH(kdrops); DETACH(rrefs);
#undef DETACH
    pf_chunks = NULL;
    pf_n = pf_start = pf_next = 0;
    pf_nt = pf_err = 0;
    stage = NULL;
    chunk_list = NULL;
    memset(dead_h, 0, sizeof(dead_h));
    memset(dead_gran, 0, sizeof(dead_gran));
}

/* Reset a fork child's shim state without touching inherited fds. An
 * earlier child handler and the parent can both dup the same application
 * open onto a recorded number. Even a kcmp match against the parent
 * cannot prove ownership. The original fds are close-on-exec. */
static void shim_reset(void)
{
    listen_fd = lease_fd = ev_wake_fd = -1;
    lease_pid = expiry_pid = 0;
    ctl_pid = 0;
    __atomic_store_n(&ev_ctl_tid, 0, __ATOMIC_SEQ_CST);
    memset(evs, 0, sizeof(evs));
    for (int i = 0; i < (int)(sizeof(evs) / sizeof(evs[0])); i++) evs[i].fd = -1;
    import_ref.slot = -1;  /* the forking thread's (the others are not in the child) */
    memset(roots, 0, sizeof(roots));  /* a reused slot has no pending subscription */
    n_roots = 0, imex_due = 0;
    forget_parent_tables();
    memset(&lgate, 0, sizeof(lgate));  /* the parent's hold is not the child's */
    memset(&mgate, 0, sizeof(mgate));
    sync_running = sync_done = 0;
    sync_tid = 0;
    keep_reset();
    /* A parent could be growing the vector at fork. Keep the loaded
     * copies' function slots, discard the parent's device lists. */
    ux_child_reset();
    ucx_dev_tab = NULL;
    cap_ucx_dev_tab = n_ucx_dev_tab = ucx_dev_live = ucx_dev_made = 0;
    /* UCX can call CUDA with mu already held during release and load. */
    mu = (pthread_mutex_t)PTHREAD_RECURSIVE_MUTEX_INITIALIZER_NP;
    pthread_mutex_t *locks[] = { &imex_mu, &untracked_mu, &sync_mu, &gate_mu, &kmu, &klmu, &ksmu,
                                 &kqmu, &kdmu, &khand_mu, &rmu, &smu, &nccl_mu, &ucx_dev_mu, &ucx_slot_mu,
                                 &ux_mu, &ux_gate_mu, &ux_holder_mu, &ux_lib_mu };
    for (size_t i = 0; i < sizeof(locks) / sizeof(locks[0]); i++) pthread_mutex_init(locks[i], NULL);
    pthread_cond_t *cvs[] = { &vop_cv, &sync_cv, &gate_cv, &bind_cv, &ux_gate_cv };
    for (size_t i = 0; i < sizeof(cvs) / sizeof(cvs[0]); i++) pthread_cond_init(cvs[i], NULL);
    kq_init();
    kq_once = (pthread_once_t)PTHREAD_ONCE_INIT;
}
static void shim_atfork_child(void)
{
    /* An earlier child handler can already have entered the shim.
     * Do not detach a second time and lose the child's own objects. */
    shim_image();
}
/* At load: the image page, and the shim's one atfork handler. */
__attribute__((constructor)) static void shim_load(void)
{
    img_init();
    ux_close_init();  /* nvsnap_ucx.c's close: resolved before any app thread */
    pthread_atfork(NULL, NULL, shim_atfork_child);
}
