/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * nvsnap-gpu-suspend — GPU checkpoint/restore via CUDA Checkpoint API.
 *
 * Uses the official cuCheckpointProcess* functions from the CUDA Driver API.
 * No ioctl replay, no cuda-checkpoint CLI.
 *
 * Usage:
 *   nvsnap-gpu-suspend [--timeout-ms N] <action> <pid> [pid ...]
 *
 *   state         Query state of each pid
 *   lock          Lock (pause CUDA) each pid
 *   checkpoint    Save GPU→host for each pid (after lock)
 *   restore       Reload host→GPU for each pid (after CRIU)
 *   unlock        Resume CUDA in each pid
 *   full-save     Lock ALL pids, then checkpoint ALL pids.
 *                 On any failure, every pid is rolled back to RUNNING.
 *   full-restore  Restore ALL pids, then unlock ALL pids.
 *                 Pids are only unlocked once every pid is restored, so
 *                 NCCL peers never resume without each other.
 *   suspend       full-save, but also freeze every thread of every pid
 *                 (ptrace) except the driver's restore thread, and keep
 *                 them frozen until `resume`. Returns once all pids are
 *                 CHECKPOINTED; a background holder keeps the freeze.
 *   stop          After suspend: hand the pids over to CRIU. Every thread
 *                 is left SIGSTOPped (CRIU dumps and restores them stopped)
 *                 and the holder exits.
 *   resume        Restore + unlock all pids, then let them run. With a
 *                 holder (suspend) it asks the holder; otherwise (after
 *                 stop + CRIU restore, or full-save) it freezes every thread
 *                 except the restore thread itself, SIGCONTs, restores.
 *   open          After resume --hold-gate: let the pids' GPU launches through.
 *   mx-pause      Before suspend: ModelExpress in each pid stops serving its
 *                 weights to peers and drops its NIXL/RDMA state, which CRIU
 *                 cannot dump. Each reply counts the RDMA device files the
 *                 pid still has open or mapped; mx-pause fails while any
 *                 are left (RDMA outside ModelExpress, too), but NCCL's
 *                 through libnvsnap_ibv, which suspend releases. Needs
 *                 ModelExpress >= 0.7: with an earlier one, mx-pause fails
 *                 (the load context is gone, nothing to pause); upgrade it.
 *                 When it fails, every pid is mx-resumed.
 *   mx-resume     After open (or resume without --hold-gate): ModelExpress
 *                 registers the weights again and republishes them. After a
 *                 restore into another pod, pass --host with that pod's IP:
 *                 the restored process still has the captured pod's address
 *                 and would publish it, unreachable from other pods.
 *   nixl-pause    Before suspend (after mx-pause, if both): vLLM's NIXL KV
 *                 connector (disaggregated prefill/decode) in each pid stops:
 *                 the engine takes no new requests, waits for KV transfers in
 *                 flight, and drops its NIXL agent and RDMA state. Fails, as
 *                 mx-pause does, while any RDMA device file is left other
 *                 than NCCL's through libnvsnap_ibv (which suspend
 *                 releases), or when the process's UCX is not 1.21 to 1.23
 *                 (restored into another pod, it would keep the old pod's
 *                 routes); then every pid is resumed. The reply names the
 *                 UCX ("..., UCX 1.22.0").
 *   nixl-resume   After open: the connectors come back under a new engine id
 *                 and the engine takes requests again. --host as for
 *                 mx-resume: the address decode engines reach it at.
 *   gpus [FILE]   Print (or write to FILE) the UUIDs of the GPUs visible here.
 *
 * --hold-gate (resume after stop + CRIU restore): the pids run, but their
 * GPU launches wait in libnvsnap_gpushare's gate until `open`. Multi-node
 * NVLink: open once every node has resumed. A node that launches first
 * writes to multicast memory (NCCL NVLS) that another node has not bound
 * again yet; those writes are lost and the kernels waiting for them spin.
 * A library that predates it resumes as without it.
 * --sync-open MS (resume after stop, with --fabric-map; not with
 * --hold-gate): the same for a resume in place, where no one else sends
 * "open". The resume holds the launches, thaws, writes DIR/resumed
 * ("<token>", its pid and round), and lets them through ("open") once DIR/o
 * reads "<token> open": the driver writes it once every node has resumed.
 * On "<token> abort" (a node failed to resume, or did not in time), or with
 * no verdict after MS, it lets them through anyway and says "GPU launches
 * let through before every node resumed": closed gates would wedge the
 * workload for good, while an early launch only hangs it if a node has not
 * bound its memory yet. It says so too when a process's library has no
 * "resume hold lease", or could not take the lease (it opened at its
 * resume: no hold is left without a lease). Without --sync-open the resume
 * opens at once, as before. With suspend, the same for the rollback of a
 * suspend that released memory and then failed: the other nodes may be
 * rolling back too, each resumed once its own handle list came.
 * --clock-at NS (resume after stop + CRIU restore): NS is the CLOCK_MONOTONIC
 * CRIU dumped. Thaw only once the pids' clock (in their time namespace) has
 * reached it, so that no thread sees its clock behind the dump, nor the
 * restore count as time it ran (a peer it last heard from then is not
 * taken for dead). The restore's own budget must let the clock start far
 * enough behind.
 * --cache DIR (suspend, resume): node-local cache of the chunk store (e.g. on
 * NVMe; same layout): saved chunks are copied into it, and loads read it
 * first. A load does not fill it (that would slow the restore down):
 * cache-prefetch does, e.g. in the background once resumed. The cache is
 * never the only copy.
 *   cache-prefetch S C DIR   copy checkpoint C's chunks from store S into DIR
 *   cache-gc DIR MAX-GiB     LRU-evict DIR's chunks to 80% of MAX-GiB
 *
 * --store S --ckpt-dir C (suspend): processes using libnvsnap_gpushare save the
 * GPU memory it saves at "release" to the chunk store S (chunks shared by
 * every checkpoint in S, e.g. a model's weights, are stored once; C lists
 * this checkpoint's), all at once, instead of keeping it in host memory: a
 * CRIU image of them then needs S at restore.
 *
 * --gpu-map FILE (resume/restore/full-restore): FILE holds the `gpus` output
 * from where the checkpoint was taken; GPU i in FILE is restored onto the
 * i-th GPU visible here (e.g. a new pod got different physical GPUs).
 *
 * NVSNAP_GPUSHARE_RESUME_DIAG (resume; diagnostic): after "resume", before
 * the threads run, "delay:S" waits S seconds, "imp" makes every process read
 * every mapping of another process's allocation, "all" those and every
 * allocation it shares (what NVSNAP_GPUSHARE_VERIFY=1 reads at resume),
 * "none" nothing. Each process logs the wall-clock time ("touch"), to order
 * the nodes' resumes. Read from this tool's environment, so one capture can
 * be restored under each.
 *
 * Why suspend: a CHECKPOINTED process has its pinned host buffers unmapped
 * too, but its CPU threads still run. Any CPU access to those buffers
 * (e.g. vLLM staging the next request) segfaults the process. Only CUDA
 * calls block. suspend keeps the CPU side frozen while checkpointed.
 * Needs CAP_SYS_PTRACE (or ptrace_scope=0) to attach to the pids.
 *
 * GPU memory shared between processes with cuMem (NCCL P2P) cannot be
 * restored by the driver. Run the workload with LD_PRELOAD=
 * libnvsnap_gpushare.so: suspend/resume then ask each process to release its
 * shared mappings (and multicast objects, page-locked host memory) before
 * lock (launches held back) and to re-create them at the same VA after
 * restore (see gpushare.h). Legacy CUDA IPC of memory not
 * allocated under libnvsnap_gpushare is not supported.
 *
 * Result: every run but `probe` ends with one line on stderr, its last,
 *   nvsnap-result v1 {"verb":"suspend","outcome":"failed","source":"resumed","class":"lock"}
 * and exits 0 (ok), 10 (refused), 20 (failed, source resumed) or 30
 * (failed, source in any other state). See "Result line" below and
 * docs/design/GPUSHARE.md. The text above it stays, for callers that
 * predate the line.
 *
 * Multi-GPU (TP/PP workers): pass every rank's pid in ONE invocation.
 * Locks are taken concurrently with a timeout: a rank blocked in a
 * collective whose peer is already locked cannot drain its work, so a
 * sequential lock-then-checkpoint loop can hang forever. With a timeout
 * the lock fails, everything is rolled back, and the caller can retry.
 */
#define _GNU_SOURCE  /* O_DIRECT */
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <stddef.h>
#include <fcntl.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sched.h>
#include <sys/file.h>
#include <sys/ptrace.h>
#include <sys/syscall.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <sys/time.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <cuda.h>
#include <nvml.h>

#include "gpushare.h"

#ifndef CLONE_NEWTIME
#define CLONE_NEWTIME 0x00000080  /* linux/sched.h, Linux 5.6 */
#endif

static __typeof__(cuInit) *fn_init;
static __typeof__(cuGetErrorName) *fn_errname;
static __typeof__(cuCheckpointProcessLock) *fn_lock;
static __typeof__(cuCheckpointProcessCheckpoint) *fn_ckpt;
static __typeof__(cuCheckpointProcessRestore) *fn_restore;
static __typeof__(cuCheckpointProcessUnlock) *fn_unlock;
static __typeof__(cuCheckpointProcessGetState) *fn_state;
static __typeof__(cuCheckpointProcessGetRestoreThreadId) *fn_restore_tid;

/* ── Result line ──────────────────────────────────────────────────────── */

/* Every run but probe (whose first line and exit status 2 are its own
 * answer) ends with one line on stderr, the last it prints:
 *
 *   nvsnap-result v1 {"verb":V,"outcome":O,"source":S,"class":C}
 *
 * and exits with the status O and S map to (exit_code). The caller reads
 * the outcome from this line, not from the text above it: the agent that
 * runs a restore is not always the version of the tool its checkpoint
 * recorded, and a reworded message would hide "source left suspended".
 *
 *   outcome  ok; refused: the tool declined and left the workload as it
 *            found it; failed.
 *   source   the state this run left the workload in: resumed (it runs),
 *            suspended (CUDA checkpointed, frozen or stopped for CRIU: it
 *            serves nothing), locked (CUDA locked), exited (a pid is gone),
 *            unknown.
 *   class    the step that decided it (none on success; unsynced for a
 *            resume whose launches went through before every node resumed).
 *
 * Every value is one of the fixed strings below, so the line needs no
 * escaping. A new field or class is added within v1; a new outcome or
 * source needs v2. */
#define RESULT_LINE "nvsnap-result v1 "
enum { EXIT_OK = 0, EXIT_REFUSED = 10, EXIT_FAILED_RESUMED = 20, EXIT_FAILED_OTHER = 30 };

static const char *const res_outcomes[] = {"ok", "refused", "failed", NULL};
static const char *const res_sources[] = {"resumed", "suspended", "locked", "exited", "unknown", NULL};
static const char *const res_classes[] = {
    "none", "unsynced", "usage", "state", "already-suspended", "internal", "cuda", "quiesce", "release",
    "memory", "lock", "freeze", "checkpoint", "rollback", "holder", "restore", "remap", "open", "clock",
    "ctl", "busy", "error", NULL};
static const char *const res_verbs[] = {
    "state", "lock", "checkpoint", "restore", "unlock", "full-save", "full-restore", "suspend", "stop",
    "resume", "open", "mx-pause", "mx-resume", "nixl-pause", "nixl-resume", "gpus", "cache-prefetch",
    "cache-gc", NULL};

static const char *res_verb = "";
static const char *res_outcome, *res_source, *res_class;
static const int *res_pids;  /* checked for "exited" */
static int res_n;
static int res_started;   /* past the usage checks: a failure is no longer "usage" */
static int res_none;      /* probe: no line */
static int res_unsynced;  /* SYNC_OPEN_UNSYNCED printed */
static const char *res_ok_source;  /* state: what it saw, not the verb's default */

/* The suspend holder's targets by identity (res_pids order): the start
 * time its preflight recorded for each, 0 where none was recorded (every
 * other verb: no check). A pid that then fails the check (its start time
 * cannot be read, or differs: another process has its number) is lost
 * for good: nothing is asked of it, signalled to it or done to it again,
 * not even a rollback, since what it is now was never checked. */
static unsigned long long id_start[4096];
static unsigned char id_lost[4096];
/* A pidfd per target, opened after its start time was recorded and checked
 * against it (id_pidfd_open), plus 1 (0: none). Targets are signalled
 * (SIGSTOP, SIGCONT) only through it (signal_target), never by number. */
static int id_pidfd[4096];

#ifndef SYS_pidfd_open
#define SYS_pidfd_open 434  /* the same number on every architecture */
#endif
#ifndef SYS_pidfd_send_signal
#define SYS_pidfd_send_signal 424
#endif
static int pid_start(int pid, unsigned long long *start);

static int id_index(int pid)
{
    for (int i = 0; i < res_n; i++)
        if (res_pids[i] == pid) return i;
    return -1;
}

/* 1 if pid may be acted on: no identity recorded for it, or it still has
 * the one recorded (checked again now); 0 if it is lost (printed once).
 * Runs on several threads (ctl_all_par, lock_all). */
static int pid_is_target(int pid)
{
    int i = id_index(pid);
    if (i < 0 || !id_start[i]) return 1;
    if (__atomic_load_n(&id_lost[i], __ATOMIC_RELAXED)) return 0;
    unsigned long long now = 0;
    int rd = pid_start(pid, &now);
    if (rd == 0 && now == id_start[i]) return 1;
    if (!__atomic_exchange_n(&id_lost[i], 1, __ATOMIC_RELAXED))
        fprintf(stderr, "pid=%d: its start time cannot be verified (%s): it is not the process this suspend "
                "checked, and nothing is done to it again\n", pid, rd < 0 ? "/proc unreadable: gone?" :
                "another process now");
    return 0;
}

static int ids_lost(void)
{
    for (int i = 0; i < res_n; i++)
        if (__atomic_load_n(&id_lost[i], __ATOMIC_RELAXED)) return 1;
    return 0;
}

/* s if it is one of set's strings, else dflt; set's own copy either way. */
static const char *res_pick(const char *s, const char *const *set, const char *dflt)
{
    for (int i = 0; s && set[i]; i++)
        if (!strcmp(s, set[i])) return set[i];
    return dflt;
}

static void set_result(const char *outcome, const char *source, const char *cls)
{
    res_outcome = res_pick(outcome, res_outcomes, "failed");
    res_source = res_pick(source, res_sources, "unknown");
    res_class = res_pick(cls, res_classes, "error");
}

static int verb_is(const char *const *list)
{
    for (int i = 0; list[i]; i++)
        if (!strcmp(res_verb, list[i])) return 1;
    return 0;
}

/* Where a verb leaves the workload when it succeeds. */
static const char *ok_source(void)
{
    if (res_ok_source) return res_ok_source;
    static const char *const susp[] = {"suspend", "stop", "full-save", "checkpoint", NULL};
    static const char *const locked[] = {"lock", "restore", NULL};
    return verb_is(susp) ? "suspended" : verb_is(locked) ? "locked" : "resumed";
}

/* Where a verb leaves the workload when it fails without saying more. */
static const char *fail_source(void)
{
    static const char *const susp[] = {"resume", "open", "full-restore", "stop", "mx-resume", "nixl-resume", NULL};
    /* Not "state": a state that could not be read is not known (the pid
     * may be stopped), whatever step failed. */
    static const char *const untouched[] = {"gpus", "cache-prefetch", "cache-gc", "mx-pause", "nixl-pause", "", NULL};
    return verb_is(susp) ? "suspended" : verb_is(untouched) ? "resumed" : "unknown";
}

static int exit_code(void)
{
    if (!strcmp(res_outcome, "ok")) return EXIT_OK;
    if (!strcmp(res_outcome, "refused")) return EXIT_REFUSED;
    return !strcmp(res_source, "resumed") ? EXIT_FAILED_RESUMED : EXIT_FAILED_OTHER;
}

/* Print the result line for a run that returned rc, and return its exit
 * status. rc decides success; the outcome a failure path recorded
 * (set_result) says how it failed. */
/* Test hook (the host tests define it), nothing in a build; its points
 * are listed under "suspend / resume". */
#ifndef TOOL_HOOK
#define TOOL_HOOK(name, pid) do {} while (0)
#endif
#ifndef TOOL_HOOK_PATH
#define TOOL_HOOK_PATH(name, path) do {} while (0)
#endif

/* Open pid's pidfd (id_pidfd), after its identity was recorded (id_start):
 * checked against it once open (pid_is_target), so from then on it names
 * the process recorded, and a pid number reused later never gets its
 * signals. pidfd_send_signal is tried with signal 0, so a kernel or
 * seccomp profile without it is found before anything is done. 0, or -1
 * (printed): no pidfd, or pid is lost. */
static int id_pidfd_open(int pid)
{
    int k = id_index(pid);
    if (k < 0 || !id_start[k]) {
        fprintf(stderr, "pid=%d: no identity recorded: no pidfd opened for it\n", pid);
        return -1;
    }
    int fd = (int)syscall(SYS_pidfd_open, pid, 0);
    int e = errno;
    if (fd < 0 && e == ESRCH) {  /* gone: lost (printed there) */
        pid_is_target(pid);
        return -1;
    }
    if (fd >= 0 && syscall(SYS_pidfd_send_signal, fd, 0, NULL, 0) != 0) {
        e = errno;
        close(fd);
        fd = -1;
    }
    if (fd < 0) {
        fprintf(stderr, "pid=%d: cannot open or signal a pidfd for it: %s; it is signalled only through one, never by "
                "pid number\n", pid, strerror(e));
        return -1;
    }
    TOOL_HOOK("pidfd", pid);
    if (!pid_is_target(pid)) {  /* the number may have been reused before the open */
        close(fd);
        return -1;
    }
    id_pidfd[k] = fd + 1;
    return 0;
}

/* Record each pid's identity (start time) at the start of a run that acts
 * on the pids by number, for pid_is_target before every CUDA call and
 * signal; with pidfd, also a pidfd (id_pidfd_open) for its signals. 0;
 * -2 (printed): a start time that cannot be read (nothing is known of
 * that pid); -1 (printed): no pidfd, or the pid is lost. */
static int targets_record(const int *pids, int n, int pidfd)
{
    for (int i = 0; i < n; i++) {
        unsigned long long st = 0;
        int k = id_index(pids[i]);
        if (k < 0 || pid_start(pids[i], &st) < 0 || !st) {
            fprintf(stderr, "pid=%d: its start time cannot be read: its identity cannot be recorded\n", pids[i]);
            return -2;
        }
        id_start[k] = st;
        if (pidfd && id_pidfd_open(pids[i]) < 0) return -1;
    }
    return 0;
}

/* Send sig to target pid through its pidfd (id_pidfd_open), and only if
 * it still has the identity recorded (pid_is_target, checked just before
 * the send): a lost pid is never signalled, and one without a pidfd is not
 * signalled by number instead. 0 if sent, -1 otherwise (printed). */
static int signal_target(int pid, int sig)
{
    int k = id_index(pid), fd = k >= 0 ? id_pidfd[k] - 1 : -1;
    if (fd < 0) {
        fprintf(stderr, "pid=%d: no pidfd for it: not sent signal %d (never by pid number)\n", pid, sig);
        return -1;
    }
    TOOL_HOOK("signal", pid);
    if (!pid_is_target(pid)) return -1;
    if (syscall(SYS_pidfd_send_signal, fd, sig, NULL, 0) != 0) {
        fprintf(stderr, "pid=%d: signal %d through its pidfd: %s\n", pid, sig, strerror(errno));
        return -1;
    }
    return 0;
}

static void pids_unlock(void);
static int res_group_lost;  /* the holder answered "lost": the group's other pids stay held */
static int finish_result(int rc)
{
    /* A pid lost in this run (pid_is_target) was left alone wherever it
     * was: no run that lost one can tell where its pids are. */
    if (ids_lost()) {
        if (rc == 0 || !res_outcome || !strcmp(res_outcome, "ok")) set_result("failed", "unknown", "state");
        else set_result(res_outcome, "unknown", res_class);
        rc = rc ? rc : 1;
    }
    if (rc == 0) set_result("ok", ok_source(), res_unsynced ? "unsynced" : "none");
    else if (!res_outcome || !strcmp(res_outcome, "ok")) {
        /* A usage refusal touched nothing, but the workload is where this
         * verb finds it: "resumed" only for a verb that never leaves it
         * elsewhere (fail_source). */
        if (res_started) set_result("failed", fail_source(), "error");
        else set_result("refused", fail_source(), "usage");
    }
    /* A pid that is gone: whatever this run did, nothing is left to resume. */
    for (int i = 0; rc != 0 && !res_group_lost && i < res_n; i++)
        if (kill(res_pids[i], 0) < 0 && errno == ESRCH) { res_source = "exited"; break; }
    /* The run lock goes before the result is written: a caller that acts on
     * the line is never refused as busy by this run. A holder that still
     * holds the pids keeps the lock through its own copy of the fd. */
    pids_unlock();
    TOOL_HOOK("result", res_n ? res_pids[0] : 0);
    fflush(stdout);
    fprintf(stderr, RESULT_LINE "{\"verb\":\"%s\",\"outcome\":\"%s\",\"source\":\"%s\",\"class\":\"%s\"}\n",
            res_verb, res_outcome, res_source, res_class);
    return exit_code();
}

/* The libcuda pid has mapped, in path (empty: none). Every libcuda mapping
 * is checked: a pid that maps two different ones is refused, and so is a
 * path that no longer names the file mapped there (device and inode from
 * the maps line; overlayfs reports the same ones as stat). */
static int pid_libcuda(int pid, char *path, size_t len, struct stat *st)
{
    char maps[64], line[4352];
    snprintf(maps, sizeof(maps), "/proc/%d/maps", pid);
    FILE *f = fopen(maps, "r");
    if (!f) { fprintf(stderr, "%s: %s\n", maps, strerror(errno)); return -1; }
    path[0] = 0;
    int r = 0;
    while (r == 0 && fgets(line, sizeof(line), f)) {
        char *p = strchr(line, '/'), *b;
        struct stat o, *t = path[0] ? &o : st;
        unsigned maj, min;
        unsigned long long ino;
        if (!p) continue;
        p[strcspn(p, "\n")] = 0;
        b = strrchr(p, '/') + 1;
        if (strncmp(b, "libcuda.so", 10) || (path[0] && !strcmp(p, path))) continue;
        if (stat(p, t) != 0) {
            fprintf(stderr, "pid=%d: %s: %s\n", pid, p, strerror(errno));
            r = -1;
        } else if (sscanf(line, "%*s %*s %*s %x:%x %llu", &maj, &min, &ino) != 3 ||
                   t->st_dev != makedev(maj, min) || t->st_ino != ino) {
            fprintf(stderr, "pid=%d: %s is not the file it maps there (replaced?): not loaded\n", pid, p);
            r = -1;
        } else if (!path[0]) {
            snprintf(path, len, "%s", p);
        } else if (o.st_dev != st->st_dev || o.st_ino != st->st_ino) {
            fprintf(stderr, "pid=%d maps two libcudas, %s and %s: one checkpoint cannot serve both\n", pid, path, p);
            r = -1;
        }
    }
    if (r == 0 && ferror(f)) {  /* not "no libcuda": that would load libcuda.so.1 */
        fprintf(stderr, "%s: read error\n", maps);
        r = -1;
    }
    fclose(f);
    return r;
}

/* Only root, or this tool's own user, can change st: it owns it and nobody
 * else may write it (a sticky directory, as /tmp, only keeps their entries
 * apart). The tool runs as root in the workload's mount namespace and loads
 * what passes, so any other owner could have it run their code. */
static int trusted(const struct stat *st)
{
    if (st->st_uid != 0 && st->st_uid != geteuid()) return 0;
    return !(st->st_mode & (S_IWGRP | S_IWOTH)) || (S_ISDIR(st->st_mode) && (st->st_mode & S_ISVTX));
}

/* Open the libcuda at path for dlopen if it and every directory above it is
 * trusted; -1 (with the reason) otherwise. Loaded through /proc/self/fd, so
 * the file checked is the file loaded. */
static int open_trusted(const char *path, const struct stat *want)
{
    char dir[4096];
    struct stat st;
    snprintf(dir, sizeof(dir), "%s", path);
    for (char *e = strrchr(dir, '/'); e; e = strrchr(dir, '/')) {
        *e = 0;
        const char *d = *dir ? dir : "/";
        if (lstat(d, &st) != 0 || !S_ISDIR(st.st_mode) || !trusted(&st)) {
            fprintf(stderr, "%s: directory %s is not root's or can be written by others: not loaded\n", path, d);
            return -1;
        }
        if (!*dir) break;
    }
    int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
    if (fd < 0) { fprintf(stderr, "%s: %s\n", path, strerror(errno)); return -1; }
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || !trusted(&st) ||
        st.st_dev != want->st_dev || st.st_ino != want->st_ino) {
        fprintf(stderr, "%s: not root's, can be written by others, or changed: not loaded\n", path);
        close(fd);
        return -1;
    }
    return fd;
}

/* The checkpoint API must come from the libcuda the pids use. An image with
 * CUDA's forward-compatibility libcuda (compat/, newer than the driver) maps
 * that one, while libcuda.so.1 here is the driver's: asked through the
 * driver's, a checkpoint returns CUDA_SUCCESS but leaves the processes'
 * device mappings (CRIU cannot dump them), and their state reads wrong, so a
 * resume skips the restore and then waits for good. Pids with no libcuda
 * mapped do not choose; without any, libcuda.so.1. The pids' libcuda is
 * loaded only if trusted (open_trusted): the workload picks it. */
static int load_api(const int *pids, int n)
{
    char lib[4096] = "libcuda.so.1", path[4096];
    struct stat st, first;
    memset(&first, 0, sizeof(first));  /* set with from: older gcc cannot tell */
    int from = -1;
    for (int i = 0; i < n; i++) {
        if (pid_libcuda(pids[i], path, sizeof(path), &st) < 0) return -1;
        if (!path[0]) continue;
        if (from < 0) {
            snprintf(lib, sizeof(lib), "%s", path);
            first = st, from = pids[i];
        } else if (st.st_dev != first.st_dev || st.st_ino != first.st_ino) {
            fprintf(stderr, "pid=%d uses %s, pid=%d %s: one checkpoint cannot serve both\n",
                    from, lib, pids[i], path);
            return -1;
        }
    }
    int fd = -1;
    char fdpath[32];
    if (from >= 0) {
        if ((fd = open_trusted(lib, &first)) < 0) return -1;
        snprintf(fdpath, sizeof(fdpath), "/proc/self/fd/%d", fd);
    }
    void *h = dlopen(fd >= 0 ? fdpath : lib, RTLD_LAZY);
    if (fd >= 0) close(fd);
    if (!h) { fprintf(stderr, "Cannot load %s: %s\n", lib, dlerror()); return -1; }

    fn_init = dlsym(h, "cuInit");
    fn_errname = dlsym(h, "cuGetErrorName");
    fn_lock = dlsym(h, "cuCheckpointProcessLock");
    fn_ckpt = dlsym(h, "cuCheckpointProcessCheckpoint");
    fn_restore = dlsym(h, "cuCheckpointProcessRestore");
    fn_unlock = dlsym(h, "cuCheckpointProcessUnlock");
    fn_state = dlsym(h, "cuCheckpointProcessGetState");
    fn_restore_tid = dlsym(h, "cuCheckpointProcessGetRestoreThreadId");

    if (!fn_init || !fn_lock || !fn_ckpt || !fn_restore || !fn_unlock || !fn_state) {
        fprintf(stderr, "CUDA Checkpoint API not available (need driver 555+)\n");
        return -1;
    }

    /* Restore requires cuInit (or persistence mode) in the caller. */
    CUresult r = fn_init(0);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "cuInit failed: %d\n", r);
        return -1;
    }
    return 0;
}

static const char *err_name(CUresult r)
{
    const char *s = NULL;
    if (fn_errname && fn_errname(r, &s) == CUDA_SUCCESS && s)
        return s;
    return "UNKNOWN_ERROR";
}

static const char *state_name(CUprocessState s)
{
    switch (s) {
    case CU_PROCESS_STATE_RUNNING: return "RUNNING";
    case CU_PROCESS_STATE_LOCKED: return "LOCKED";
    case CU_PROCESS_STATE_CHECKPOINTED: return "CHECKPOINTED";
    case CU_PROCESS_STATE_FAILED: return "FAILED";
    default: return "UNKNOWN";
    }
}

static int thread_stopped(int pid, int tid)
{
    char path[96], buf[512];
    snprintf(path, sizeof(path), "/proc/%d/task/%d/stat", pid, tid);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    char *p = fgets(buf, sizeof(buf), fp) ? strrchr(buf, ')') : NULL;
    fclose(fp);
    return p && p[1] == ' ' && (p[2] == 'T' || p[2] == 't');
}

/* 1 if pid's CUDA restore thread is stopped, 0 if not (or it cannot be
 * told), -1 if pid is lost (pid_is_target): not an answer, and nothing
 * may be asked of it. CUDA state queries are served by that thread and
 * block forever while it is stopped (SIGSTOP / CRIU). */
static int is_stopped(int pid)
{
    int tid = -1;
    TOOL_HOOK("cuda-tid", pid);
    if (!pid_is_target(pid)) return -1;
    if (!fn_restore_tid || fn_restore_tid(pid, &tid) != CUDA_SUCCESS || tid <= 0) return 0;
    return thread_stopped(pid, tid);
}

/* 0, or -1 when the query failed or pid is lost (pid_is_target, here or
 * in is_stopped: never queried), or -2 when pid is SIGSTOPped. */
static int get_state(int pid, CUprocessState *s)
{
    if (!pid_is_target(pid)) return -1;
    TOOL_HOOK("state", pid);
    int st = is_stopped(pid);
    if (st < 0) return -1;
    if (st > 0) {
        fprintf(stderr, "pid=%d is SIGSTOPped (after stop / CRIU restore); "
                        "CUDA state unavailable until resume\n", pid);
        return -2;
    }
    TOOL_HOOK("cuda-state", pid);
    if (!pid_is_target(pid)) return -1;  /* again, just before the driver call */
    CUresult r = fn_state(pid, s);
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "pid=%d get_state failed: %s\n", pid, err_name(r));
        return -1;
    }
    return 0;
}

static int do_lock(int pid, unsigned timeout_ms)
{
    CUcheckpointLockArgs args;
    memset(&args, 0, sizeof(args));
    args.timeoutMs = timeout_ms;
    TOOL_HOOK("cuda-lock", pid);
    if (!pid_is_target(pid)) return -1;
    CUresult r = fn_lock(pid, &args);
    printf("pid=%d lock=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

static int do_checkpoint(int pid)
{
    TOOL_HOOK("cuda-checkpoint", pid);
    if (!pid_is_target(pid)) return -1;
    CUresult r = fn_ckpt(pid, NULL);
    printf("pid=%d checkpoint=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

static __typeof__(cuDeviceGetCount) *fn_dev_count;
static __typeof__(cuDeviceGet) *fn_dev_get;
static CUresult (*fn_dev_uuid)(CUuuid *, CUdevice);
static __typeof__(cuDeviceGetAttribute) *fn_dev_attr;
static __typeof__(cuDeviceGetPCIBusId) *fn_dev_bus;

static void uuid_str(const CUuuid *u, char out[41])
{
    const unsigned char *b = (const unsigned char *)u->bytes;
    snprintf(out, 41, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-"
             "%02x%02x%02x%02x%02x%02x", b[0], b[1], b[2], b[3], b[4], b[5],
             b[6], b[7], b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]);
}

#if CUDA_VERSION >= 13000
static int parse_uuid(const char *str, CUuuid *u)
{
    unsigned char *b = (unsigned char *)u->bytes;
    int i = 0;
    if (strncmp(str, "GPU-", 4) == 0) str += 4;
    for (; *str && i < 16; str++) {
        if (*str == '-') continue;
        unsigned v;
        if (sscanf(str, "%2x", &v) != 1) return -1;
        b[i++] = (unsigned char)v;
        str++;
    }
    return i == 16 ? 0 : -1;
}
#endif

static int visible_gpus(CUuuid *out, int max)
{
    void *h = dlopen("libcuda.so.1", RTLD_LAZY);
    fn_dev_count = dlsym(h, "cuDeviceGetCount");
    fn_dev_get = dlsym(h, "cuDeviceGet");
    fn_dev_attr = dlsym(h, "cuDeviceGetAttribute");
    fn_dev_bus = dlsym(h, "cuDeviceGetPCIBusId");
    fn_dev_uuid = dlsym(h, "cuDeviceGetUuid_v2");
    if (!fn_dev_uuid) fn_dev_uuid = dlsym(h, "cuDeviceGetUuid");
    int n = 0;
    if (!fn_dev_count || !fn_dev_get || !fn_dev_uuid || fn_dev_count(&n) != CUDA_SUCCESS)
        return -1;
    for (int i = 0; i < n && i < max; i++) {
        CUdevice d;
        if (fn_dev_get(&d, i) != CUDA_SUCCESS || fn_dev_uuid(&out[i], d) != CUDA_SUCCESS)
            return -1;
    }
    return n < max ? n : max;
}

/*
 * probe: is the GPU visible here usable without libnvsnap_gpushare? The
 * caller makes one GPU visible (CUDA_VISIBLE_DEVICES=<UUID>); the probe
 * opens a context on it, fills a buffer, reads it back and frees it. It
 * prints "ok", or the step that failed and the driver's error name
 * ("context CUDA_ERROR_UNKNOWN"), and exits 0 or 2. It exits 1, with the
 * reason on stderr, when it cannot ask the driver at all: the driver
 * library does not load or lacks an entry point.
 */
static const char *libcuda_path = "libcuda.so.1";  /* --libcuda */
static const char *mx_host;  /* --host (mx-resume, nixl-resume) */

#define PROBE_BYTES (1 << 20)

static int probe_failed(const char *step, CUresult r, __typeof__(cuGetErrorName) *name)
{
    const char *s = NULL;
    if (!name || name(r, &s) != CUDA_SUCCESS || !s)
        s = "CUDA_ERROR_UNRECOGNIZED";
    printf("%s %s\n", step, s);
    return 2;
}

static int probe(void)
{
    void *h = dlopen(libcuda_path, RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "cannot load %s: %s\n", libcuda_path, dlerror()); return 1; }
    __typeof__(cuInit) *init = dlsym(h, "cuInit");
    __typeof__(cuGetErrorName) *name = dlsym(h, "cuGetErrorName");
    __typeof__(cuDeviceGetCount) *count = dlsym(h, "cuDeviceGetCount");
    __typeof__(cuDeviceGet) *get = dlsym(h, "cuDeviceGet");
    __typeof__(cuDevicePrimaryCtxRetain) *retain = dlsym(h, "cuDevicePrimaryCtxRetain");
    __typeof__(cuDevicePrimaryCtxRelease) *release = dlsym(h, "cuDevicePrimaryCtxRelease_v2");
    __typeof__(cuCtxSetCurrent) *set = dlsym(h, "cuCtxSetCurrent");
    __typeof__(cuMemAlloc) *alloc = dlsym(h, "cuMemAlloc_v2");
    __typeof__(cuMemsetD8) *fill = dlsym(h, "cuMemsetD8_v2");
    __typeof__(cuMemcpyDtoH) *dtoh = dlsym(h, "cuMemcpyDtoH_v2");
    __typeof__(cuCtxSynchronize) *sync = dlsym(h, "cuCtxSynchronize");
    __typeof__(cuMemFree) *mfree = dlsym(h, "cuMemFree_v2");
    if (!init || !count || !get || !retain || !release || !set || !alloc || !fill || !dtoh || !sync || !mfree) {
        fprintf(stderr, "%s lacks an entry point the probe uses\n", libcuda_path);
        return 1;
    }
    CUresult r = init(0);
    if (r != CUDA_SUCCESS) return probe_failed("init", r, name);
    int n = 0;
    if ((r = count(&n)) != CUDA_SUCCESS) return probe_failed("count", r, name);
    if (n != 1) {
        /* The caller names one GPU: none visible is the driver not
         * offering it; more is a caller that named none. */
        if (n == 0) return probe_failed("count", CUDA_ERROR_NO_DEVICE, name);
        fprintf(stderr, "%d GPUs visible; the probe checks one (set CUDA_VISIBLE_DEVICES)\n", n);
        return 1;
    }
    CUdevice d;
    CUcontext ctx;
    CUdeviceptr buf;
    static unsigned char back[PROBE_BYTES];
    if ((r = get(&d, 0)) != CUDA_SUCCESS) return probe_failed("device", r, name);
    if ((r = retain(&ctx, d)) != CUDA_SUCCESS) return probe_failed("context", r, name);
    if ((r = set(ctx)) != CUDA_SUCCESS) return probe_failed("context", r, name);
    if ((r = alloc(&buf, PROBE_BYTES)) != CUDA_SUCCESS) return probe_failed("alloc", r, name);
    if ((r = fill(buf, 0xa5, PROBE_BYTES)) != CUDA_SUCCESS) return probe_failed("write", r, name);
    if ((r = sync()) != CUDA_SUCCESS) return probe_failed("write", r, name);
    if ((r = dtoh(back, buf, PROBE_BYTES)) != CUDA_SUCCESS) return probe_failed("read", r, name);
    for (size_t i = 0; i < PROBE_BYTES; i++) {
        if (back[i] != 0xa5) {
            printf("read MISMATCH\n");
            return 2;
        }
    }
    if ((r = mfree(buf)) != CUDA_SUCCESS) return probe_failed("free", r, name);
    if ((r = release(d)) != CUDA_SUCCESS) return probe_failed("context", r, name);
    printf("ok\n");
    return 0;
}

#define MAX_GPUS 64
static const char *gpu_map_file;
static const char *store_dir, *ckpt_dir, *cache_dir, *fabric_dir;
static int hold_gate;  /* --hold-gate */
static unsigned sync_open_ms;  /* --sync-open */
static unsigned memory_vote_ms;  /* --memory-vote: the rollback's sync-open wait */
static int sync_gate;  /* resume_unheld, or undo, with --sync-open: hold, then open_synced */
static int held_fallback;  /* resume_held: processes resumed without the hold (see there) */
/* A process replied that it must be replaced (its UCX was half made again
 * by a failed load, nvsnap_ucx.c): no resume can bring it back, so the
 * failure says so instead of asking for a re-run. Set by any ctl thread. */
static int must_replace;
#define MUST_REPLACE "must be replaced"
#define REPLACE_NOTE ": the restore failed for good (a process " MUST_REPLACE ", above): replace the workload, " \
                     "do not re-run resume"
static long long clock_at = -1;  /* --clock-at, ns */
static int resume_held(const int *pids, int n);

static int do_restore(int pid)
{
    void *args = NULL;
#if CUDA_VERSION >= 13000
    CUcheckpointGpuPair pairs[MAX_GPUS];
    CUcheckpointRestoreArgs rargs;
    memset(&rargs, 0, sizeof(rargs));
    if (gpu_map_file) {
        CUuuid now[MAX_GPUS];
        int n_now = visible_gpus(now, MAX_GPUS), n = 0;
        char line[128];
        FILE *fp = fopen(gpu_map_file, "r");
        if (!fp || n_now < 0) {
            fprintf(stderr, "cannot read %s or query GPUs\n", gpu_map_file);
            if (fp) fclose(fp);
            return -1;
        }
        while (n < MAX_GPUS && fgets(line, sizeof(line), fp)) {
            if (parse_uuid(line, &pairs[n].oldUuid) < 0) continue;
            if (n >= n_now) { fprintf(stderr, "%s lists more GPUs than visible\n", gpu_map_file); fclose(fp); return -1; }
            pairs[n].newUuid = now[n];
            char a[41], b[41];
            uuid_str(&pairs[n].oldUuid, a);
            uuid_str(&pairs[n].newUuid, b);
            printf("pid=%d gpu map %s -> %s\n", pid, a, b);
            n++;
        }
        fclose(fp);
        rargs.gpuPairs = pairs;
        rargs.gpuPairsCount = n;
        args = &rargs;
    }
#else
    if (gpu_map_file) {
        fprintf(stderr, "--gpu-map needs CUDA 13 headers (CUcheckpointGpuPair)\n");
        return -1;
    }
#endif
    TOOL_HOOK("cuda-restore", pid);
    if (!pid_is_target(pid)) return -1;
    CUresult r = fn_restore(pid, args);
    printf("pid=%d restore=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

static int do_unlock(int pid)
{
    TOOL_HOOK("cuda-unlock", pid);
    if (!pid_is_target(pid)) return -1;
    CUresult r = fn_unlock(pid, NULL);
    printf("pid=%d unlock=%s\n", pid, err_name(r));
    return r == CUDA_SUCCESS ? 0 : -1;
}

/* ── Concurrent lock ──────────────────────────────────────────────────── */

struct lock_job {
    pthread_t thread;
    int started;  /* thread created: join it, then read ret */
    int pid;
    unsigned timeout_ms;
    int ret;
};

static void *lock_thread(void *arg)
{
    struct lock_job *j = arg;
    j->ret = do_lock(j->pid, j->timeout_ms);
    return NULL;
}

/* Lock every RUNNING pid concurrently; already-LOCKED pids are skipped. */
static int lock_all(const int *pids, int n, unsigned timeout_ms)
{
    struct lock_job *jobs = calloc(n, sizeof(*jobs));
    int failures = 0;

    for (int i = 0; i < n; i++) {
        CUprocessState s;
        jobs[i].pid = pids[i];
        jobs[i].timeout_ms = timeout_ms;
        if (get_state(pids[i], &s) < 0) { failures++; continue; }
        if (s == CU_PROCESS_STATE_LOCKED) continue;
        if (s != CU_PROCESS_STATE_RUNNING) {
            fprintf(stderr, "pid=%d cannot lock from state %s\n",
                    pids[i], state_name(s));
            failures++;
            continue;
        }
        if (pthread_create(&jobs[i].thread, NULL, lock_thread, &jobs[i]) != 0) {
            fprintf(stderr, "pid=%d pthread_create failed\n", pids[i]);
            failures++;
            continue;
        }
        jobs[i].started = 1;
    }
    for (int i = 0; i < n; i++) {
        if (!jobs[i].started) continue;
        pthread_join(jobs[i].thread, NULL);  /* ret is the thread's only after this */
        if (jobs[i].ret != 0) failures++;
    }

    free(jobs);
    return failures ? -1 : 0;
}

/* Bring every pid back to RUNNING after a failed full-save. */
/* Returns the number of pids left not RUNNING. */
static int rollback(const int *pids, int n)
{
    int bad = 0;
    fprintf(stderr, "rolling back %d pid(s) to RUNNING\n", n);
    for (int i = 0; i < n; i++) {
        CUprocessState s;
        if (get_state(pids[i], &s) < 0) { bad++; continue; }
        if (s == CU_PROCESS_STATE_CHECKPOINTED) {
            if (do_restore(pids[i]) < 0) { bad++; continue; }
            s = CU_PROCESS_STATE_LOCKED;
        }
        if (s == CU_PROCESS_STATE_LOCKED && do_unlock(pids[i]) < 0) { bad++; continue; }
        /* RUNNING is checked, not assumed: a process the driver left
         * FAILED (or any state not undone above) does not run as before. */
        if (get_state(pids[i], &s) < 0 || s != CU_PROCESS_STATE_RUNNING) {
            if (s == CU_PROCESS_STATE_FAILED) fprintf(stderr, "pid %d: CUDA state FAILED; it cannot run again\n", pids[i]);
            bad++;
        }
    }
    return bad;
}

/* Run fn on every pid at once (the driver checkpoints and restores each
 * process independently); returns the number of failures. */
struct pid_job { int pid; int (*fn)(int); int r; };

static void *pid_thread(void *arg)
{
    struct pid_job *j = arg;
    j->r = j->fn(j->pid);
    return NULL;
}

static int each_par(const int *pids, int n, int (*fn)(int))
{
    struct pid_job *j = calloc(n, sizeof(*j));
    pthread_t *t = calloc(n, sizeof(*t));
    int failures = 0;
    for (int i = 0; i < n; i++) {
        j[i] = (struct pid_job){ pids[i], fn, -1 };
        if (pthread_create(&t[i], NULL, pid_thread, &j[i]) != 0) pid_thread(&j[i]), t[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        if (t[i]) pthread_join(t[i], NULL);
        failures += j[i].r < 0;
    }
    free(j);
    free(t);
    return failures;
}

static int full_save(const int *pids, int n, unsigned timeout_ms)
{
    if (lock_all(pids, n, timeout_ms) < 0) {
        set_result("failed", rollback(pids, n) ? "suspended" : "resumed", "lock");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        if (do_checkpoint(pids[i]) < 0) {
            set_result("failed", rollback(pids, n) ? "suspended" : "resumed", "checkpoint");
            return -1;
        }
    }
    return 0;
}

static int full_restore(const int *pids, int n)
{
    /* Restore every CHECKPOINTED pid; LOCKED pids were already restored
     * and RUNNING ones also unlocked (e.g. by a previous run that failed
     * later, in "remap"), so re-running is safe and lets a resume retry. */
    int failures = 0, *todo = calloc(n, sizeof(int)), nt = 0;
    for (int i = 0; i < n; i++) {
        CUprocessState s;
        if (get_state(pids[i], &s) < 0) { failures++; continue; }
        if (s == CU_PROCESS_STATE_LOCKED || s == CU_PROCESS_STATE_RUNNING) continue;
        if (s != CU_PROCESS_STATE_CHECKPOINTED) {
            fprintf(stderr, "pid=%d cannot restore from state %s\n",
                    pids[i], state_name(s));
            failures++;
            continue;
        }
        todo[nt++] = pids[i];
    }
    /* A pid lost or unreadable in the scan: none is restored (a group with
     * a lost rank stays as it is, see the holder's resume). */
    if (!failures) failures += each_par(todo, nt, do_restore);
    free(todo);
    if (failures) {
        fprintf(stderr, "%d pid(s) not restored; restored pids stay LOCKED "
                        "(re-run full-restore to retry)\n", failures);
        return -1;
    }

    for (int i = 0; i < n; i++) {
        CUprocessState s;
        if (get_state(pids[i], &s) < 0) failures++;
        else if (s == CU_PROCESS_STATE_LOCKED && do_unlock(pids[i]) < 0) failures++;
    }
    return failures ? -1 : 0;
}

/* ── Thread freeze (ptrace) ───────────────────────────────────────────── */

/* The library's own threads in a pid, from its "tids" reply (do_tids in
 * gpushare.c): role ('c' control, 'k' keeper, 's' sync), tid and start
 * time. Told by tid and start time, never by name. */
struct own { int n; char role[4]; int tid[4]; unsigned long long st[4]; };

struct frozen {
    int *tids;
    int *sigs;  /* signal caught while stopping, re-injected on thaw */
    int n, cap;
    int keep;   /* the CUDA restore thread, left running */
    struct own own;
    int asked;  /* own came from the library (else the threads left running are checked later: own_check) */
    int left[8], n_left;  /* not asked: the threads left running for their name, checked by own_check */
};

static int frozen_has(const struct frozen *f, int tid)
{
    for (int i = 0; i < f->n; i++)
        if (f->tids[i] == tid) return 1;
    return 0;
}

/* Start times (/proc stat field 22) are boottime ticks, and the kernel
 * shifts them by the boottime offset of the READER's time namespace.
 * A CRIU restore puts the restored tree in a time namespace of its own
 * (docs/design/RESTORE-CLOCK-GPU-RELOAD.md), so the same thread reads
 * one start time from inside that namespace and another from outside.
 * libnvsnap_gpushare names its threads ("tids") with the start times it
 * reads in its own namespace, and every start time this tool records
 * (identities, markers, holders) is compared again by later runs, which
 * the agent may start in other namespaces. So the tool reads every start
 * time as the process itself reads it: in pid's time namespace. Same
 * namespace (or no time namespaces): read here, as always. Another one:
 * read by a child that joins it (ns_read). */

/* This tool's own time namespace (it never changes in a run): 1 and its
 * identity in *me, 0 on a kernel without time namespaces, -1 (errno) if
 * it cannot be read. Read once; a failure is read again next time. */
static int self_timens(struct stat *me)
{
    static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;
    static int known;  /* 0 not read, 1 read, 2 the kernel has none */
    static struct stat st;
    pthread_mutex_lock(&mu);
    if (!known) {
        if (stat("/proc/self/ns/time", &st) == 0) known = 1;
        else if (errno == ENOENT) known = 2;
    }
    int k = known, e = errno;
    if (k == 1) *me = st;
    pthread_mutex_unlock(&mu);
    if (!k) { errno = e; return -1; }
    return k == 1;
}

/* 1 if the task whose time namespace link is ns (/proc/<pid>/ns/time, or
 * a thread's /proc/<pid>/task/<tid>/ns/time: a thread outlives an exited
 * leader, whose links are gone) lives in another time namespace than this
 * tool, 0 if in the same one or the kernel has none, -1 if that cannot be
 * told (errno). */
static int other_timens(const char *ns)
{
    struct stat me, it;
    int has = self_timens(&me);
    if (has <= 0) return has;
    if (stat(ns, &it) != 0) {
        /* Gone, or a zombie (no namespaces left): read here, as always. A
         * zombie in another namespace then reads another start time than
         * the one recorded, and is treated as lost, as it is. */
        if (errno == ENOENT || errno == ESRCH) return 0;
        return -1;
    }
    return me.st_dev != it.st_dev || me.st_ino != it.st_ino;
}

/* The reader child's reply: errno (0: read) and the length, then the
 * bytes. The parent reads exactly that, never up to end of file: another
 * thread's child, made at the same moment, may hold the pipe open. */
struct ns_reply { int err; int len; };

/* One read of path in the time namespace of ns (see other_timens) by a
 * child: the bytes (at most n - 1, NUL-terminated), or -1 with errno; EIO
 * if the child ended without a reply. */
static ssize_t ns_read_once(const char *ns, const char *path, char *b, size_t n)
{
    int nsfd = open(ns, O_RDONLY | O_CLOEXEC);
    if (nsfd < 0) return -1;
    int pp[2];
    if (pipe2(pp, O_CLOEXEC) != 0) { int e = errno; close(nsfd); errno = e; return -1; }
    long c = syscall(SYS_clone, (unsigned long)SIGCHLD, 0UL, 0UL, 0UL, 0UL);
    if (c == 0) {
        /* The child: system calls only, then exit. */
        struct { struct ns_reply h; char buf[1024]; } m = { { 0, 0 }, { 0 } };
        if (syscall(SYS_setns, nsfd, CLONE_NEWTIME) != 0) m.h.err = errno;
        else {
            long fd = syscall(SYS_openat, AT_FDCWD, path, O_RDONLY | O_CLOEXEC);
            if (fd < 0) m.h.err = errno;
            else {
                long k = syscall(SYS_read, (int)fd, m.buf, sizeof(m.buf));
                if (k < 0) m.h.err = errno;
                else m.h.len = (int)k;
            }
        }
        /* One write of at most 1032 bytes to an empty pipe: atomic. */
        syscall(SYS_write, pp[1], &m, sizeof(m.h) + (size_t)m.h.len);
        syscall(SYS_exit_group, 0);
    }
    int ce = errno;
    close(nsfd);
    close(pp[1]);
    if (c < 0) { close(pp[0]); errno = ce; return -1; }
    struct { struct ns_reply h; char buf[1024]; } m;
    ssize_t r;
    while ((r = read(pp[0], &m, sizeof(m))) < 0 && errno == EINTR) {}
    close(pp[0]);
    while (waitpid((pid_t)c, NULL, 0) < 0 && errno == EINTR) {}
    if (r < (ssize_t)sizeof(m.h) || m.h.len < 0 || r != (ssize_t)sizeof(m.h) + m.h.len) { errno = EIO; return -1; }
    if (m.h.err) { errno = m.h.err; return -1; }
    size_t k = (size_t)m.h.len < n - 1 ? (size_t)m.h.len : n - 1;
    memcpy(b, m.buf, k);
    b[k] = 0;
    return (ssize_t)k;
}

/* ns_read_once, again on a transient failure: no child could be made
 * (EAGAIN, ENOMEM) or it ended without a reply (EIO). At most 5 tries,
 * 10 ms apart: the reads run on the freeze and release paths, where giving
 * up fails the capture. */
static ssize_t ns_read(const char *ns, const char *path, char *b, size_t n)
{
    ssize_t k = -1;
    for (int t = 0; t < 5; t++) {
        if (t) usleep(10000);
        k = ns_read_once(ns, path, b, n);
        if (k >= 0 || (errno != EAGAIN && errno != ENOMEM && errno != EIO)) break;
    }
    return k;
}

/* For a read of path (a /proc file of pid; ns is the time namespace link
 * of the task it describes) as that task reads it (see above): 0 when this
 * tool reads it as the task does (the same namespace, or none: the caller
 * reads path itself, as always); else the bytes read in the task's
 * namespace, NUL-terminated, or -1 with errno (printed unless it is gone). */
static ssize_t timens_read(int pid, const char *ns, const char *path, char *b, size_t n)
{
    int other = other_timens(ns);
    if (other == 0) return 0;
    if (other < 0) {
        int e = errno;
        fprintf(stderr, "pid=%d: cannot tell which time namespace %s is in (%s): its start time is not read\n", pid,
                path, strerror(e));
        errno = e;
        return -1;
    }
    ssize_t k = ns_read(ns, path, b, n);
    if (k == 0) { errno = EIO; return -1; }  /* /proc stat is never empty */
    if (k < 0 && errno != ENOENT && errno != ESRCH) {
        int e = errno;
        fprintf(stderr, "pid=%d: %s cannot be read in its time namespace (%s): its start time is not read\n", pid,
                path, strerror(e));
        errno = e;
    }
    return k;
}

/* tid's start time in pid (/proc stat field 22), as pid reads it: 0 if
 * it is gone (ENOENT, ESRCH), -1 if it cannot be read otherwise. */
static long long tid_start(int pid, int tid)
{
    char path[64], b[512];
    char ns[64];
    snprintf(path, sizeof(path), "/proc/%d/task/%d/stat", pid, tid);
    snprintf(ns, sizeof(ns), "/proc/%d/task/%d/ns/time", pid, tid);
    ssize_t k = timens_read(pid, ns, path, b, sizeof(b));
    if (k == 0) {
        int fd = open(path, O_RDONLY | O_CLOEXEC);
        k = fd < 0 ? -1 : read(fd, b, sizeof(b) - 1);
        int e = errno;
        if (fd >= 0) close(fd);
        if (k >= 0) b[k] = 0;
        errno = e;
    }
    if (k < 0) return errno == ENOENT || errno == ESRCH ? 0 : -1;
    char *q = strrchr(b, ')');
    unsigned long long st;
    if (!q || sscanf(q + 2, "%*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %*d %*d %*d %*d %*d %*d %llu", &st) != 1)
        return -1;
    return (long long)st;
}

static int ctl_rep(int pid, const char *cmd, char *out, size_t outlen, int quiet);

/* pid's library's own threads ("tids"). 0, also when pid has no control
 * socket (none); -1 otherwise (printed). */
static int own_threads(int pid, struct own *o)
{
    char rep[GPUSHARE_REPLY_MAX] = "";
    memset(o, 0, sizeof(*o));
    int c = ctl_rep(pid, "tids", rep, sizeof(rep), 1);
    if (c == 1) return 0;
    if (c != 0 || strncmp(rep, "ok tids", 7)) {
        printf("pid=%d's libnvsnap_gpushare did not name its own threads (%s): not frozen\n", pid,
               rep[0] ? rep : "no answer");
        return -1;
    }
    char *t = rep + 7;
    int ctl = 0;
    for (int k = 0; o->n < 4 && sscanf(t, " %c:%d:%llu%n", &o->role[o->n], &o->tid[o->n], &o->st[o->n], &k) == 3;
         t += k)
        ctl |= o->role[o->n++] == 'c';
    t += strspn(t, " ");
    /* Incomplete (no control thread: it answered, so it is there; or
     * anything left unread): the freeze would stop one of them. */
    if (!ctl || *t) {
        printf("pid=%d's libnvsnap_gpushare named its own threads incompletely (%s): not frozen\n", pid, rep);
        memset(o, 0, sizeof(*o));
        return -1;
    }
    return 0;
}

/* 1 if tid is one of the library's own threads: the tid it named, at the
 * start time it named (a tid reused by an app thread has another). -1 if
 * it is a tid it named and its start time cannot be read (no free fd):
 * cannot tell. */
static int is_own(const struct own *o, int pid, int tid)
{
    for (int i = 0; i < o->n; i++)
        if (o->tid[i] == tid) {
            long long st = tid_start(pid, tid);
            if (st < 0) return -1;
            if (st == (long long)o->st[i]) return 1;
        }
    return 0;
}

/* 1 if pid still has the keeper it named before the freeze (same tid and
 * start time), or that cannot be read. */
static int has_keeper(int pid, const struct frozen *f)
{
    for (int i = 0; i < f->own.n; i++)
        if (f->own.role[i] == 'k') {
            long long st = tid_start(pid, f->own.tid[i]);
            if (st < 0 || st == (long long)f->own.st[i]) return 1;
        }
    return 0;
}

/* Only for a pid SIGSTOPped (its control thread cannot answer "tids"
 * before the freeze): 1 if tid carries one of the library's names. The
 * freeze leaves it running only until own_check. */
static int named_like_ours(int pid, int tid)
{
    char path[64], comm[32] = "";
    snprintf(path, sizeof(path), "/proc/%d/task/%d/comm", pid, tid);
    FILE *fp = fopen(path, "r");
    if (!fp) return 0;
    if (!fgets(comm, sizeof(comm), fp)) comm[0] = 0;
    fclose(fp);
    comm[strcspn(comm, "\n")] = 0;
    return !strcmp(comm, GPUSHARE_THREAD) || !strcmp(comm, GPUSHARE_KEEPER_THREAD);
}

/* Stop every thread of pid except the CUDA restore thread, which the
 * driver needs to run checkpoint/restore inside the process, and
 * libnvsnap_gpushare's own threads (control thread, keeper, sync), which
 * release and remap shared memory. ask: pid's control thread can answer
 * "tids" (pid is not SIGSTOPped), and its threads are told by tid and
 * start time; else those left running for their name must pass
 * own_check once it can. */
static int freeze_pid(int pid, struct frozen *f, int ask)
{
    if (!pid_is_target(pid)) return -1;
    if (ask && own_threads(pid, &f->own) < 0) return -1;
    f->asked = ask;
    int keep = -1;
    TOOL_HOOK("cuda-freeze-tid", pid);
    if (!pid_is_target(pid)) return -1;  /* again, after own_threads, just before the driver call */
    CUresult r = fn_restore_tid ? fn_restore_tid(pid, &keep) : CUDA_ERROR_NOT_SUPPORTED;
    if (r != CUDA_SUCCESS) {
        fprintf(stderr, "pid=%d get restore thread failed: %s\n", pid, err_name(r));
        return -1;
    }

    char path[64];
    snprintf(path, sizeof(path), "/proc/%d/task", pid);

    /* Re-scan until stable: a thread may spawn another before it is stopped. */
    for (int added = 1; added; ) {
        added = 0;
        DIR *d = opendir(path);
        if (!d) { fprintf(stderr, "pid=%d opendir %s: %s\n", pid, path, strerror(errno)); return -1; }
        struct dirent *e;
        for (errno = 0; (e = readdir(d)) != NULL; errno = 0) {
            int tid = atoi(e->d_name);
            if (tid <= 0 || tid == keep || frozen_has(f, tid)) continue;
            int own = ask ? is_own(&f->own, pid, tid) : named_like_ours(pid, tid);
            if (own < 0) {
                fprintf(stderr, "pid=%d tid=%d: cannot tell whether it is one of libnvsnap_gpushare's threads (its "
                        "start time cannot be read): not frozen\n", pid, tid);
                closedir(d);
                return -1;
            }
            if (own) {
                int seen = 0;
                for (int i = 0; i < f->n_left; i++) seen |= f->left[i] == tid;
                if (ask || seen) continue;
                if (f->n_left == (int)(sizeof(f->left) / sizeof(f->left[0]))) {
                    fprintf(stderr, "pid=%d: more than %d threads carry libnvsnap_gpushare's names\n", pid, f->n_left);
                    closedir(d);
                    return -1;
                }
                f->left[f->n_left++] = tid;
                continue;
            }
            if (f->n == f->cap) {  /* room first: a thread stopped is always recorded */
                int cap = f->cap ? 2 * f->cap : 64, *t = realloc(f->tids, cap * sizeof(int));
                if (t) f->tids = t;
                int *g = t ? realloc(f->sigs, cap * sizeof(int)) : NULL;
                if (g) f->sigs = g, f->cap = cap;
                if (!g) {
                    fprintf(stderr, "pid=%d: no memory to record its threads: not frozen\n", pid);
                    closedir(d);
                    return -1;
                }
            }
            if (ptrace(PTRACE_SEIZE, tid, 0, 0) != 0) {
                if (errno == ESRCH) continue; /* thread exited */
                fprintf(stderr, "pid=%d tid=%d ptrace seize: %s "
                                "(need CAP_SYS_PTRACE)\n", pid, tid, strerror(errno));
                closedir(d);
                return -1;
            }
            f->tids[f->n] = tid;
            f->sigs[f->n] = 0;
            f->n++;
            added = 1;

            int st;
            ptrace(PTRACE_INTERRUPT, tid, 0, 0);
            if (waitpid(tid, &st, __WALL) == tid && WIFSTOPPED(st) &&
                (st >> 16) != PTRACE_EVENT_STOP)
                f->sigs[f->n - 1] = WSTOPSIG(st); /* signal-delivery-stop */
        }
        /* A list not read through is not every thread: a partial freeze. */
        int e2 = errno;
        closedir(d);
        if (e2) { fprintf(stderr, "pid=%d readdir %s: %s: not frozen\n", pid, path, strerror(e2)); return -1; }
    }
    /* None stopped: its threads were not seen (an app has at least one). */
    if (!f->n) { fprintf(stderr, "pid=%d: no thread of its own was found to freeze: not frozen\n", pid); return -1; }
    f->keep = keep;
    printf("pid=%d froze %d thread(s), restore thread %d left running\n",
           pid, f->n, keep);
    return 0;
}

/* After a freeze that was not asked (pid SIGSTOPped), once the control
 * thread runs: every thread left running for its name must be one the
 * library names now (tid and start time). -1 otherwise (printed). */
static int own_check(int pid, struct frozen *f)
{
    if (f->asked || !f->n_left) return 0;
    if (own_threads(pid, &f->own) < 0) return -1;
    for (int i = 0; i < f->n_left; i++) {
        int own = is_own(&f->own, pid, f->left[i]);
        if (own < 0) {
            fprintf(stderr, "pid=%d tid=%d carries libnvsnap_gpushare's name, and whether it is one of its threads "
                    "cannot be told (its start time cannot be read): it ran unfrozen\n", pid, f->left[i]);
            return -1;
        }
        if (!own) {
            fprintf(stderr, "pid=%d tid=%d carries libnvsnap_gpushare's name but is not one of its threads: it ran "
                    "unfrozen\n", pid, f->left[i]);
            return -1;
        }
    }
    return 0;
}

static void thaw(struct frozen *f)
{
    for (int i = 0; i < f->n; i++)
        ptrace(PTRACE_DETACH, f->tids[i], 0, (void *)(long)f->sigs[i]);
    free(f->tids);
    free(f->sigs);
    memset(f, 0, sizeof(*f));
}

static void thaw_all(struct frozen *fz, int n)
{
    for (int i = 0; i < n; i++) thaw(&fz[i]);
}

/* ── Shared GPU memory (libnvsnap_gpushare control socket) ─────────────── */

/* Which of this run's pids (res_pids) have had a control socket: one
 * that answered once and then has none cannot be taken for a pid that
 * shares no GPU memory (its launches may still be held). Set from
 * ctl_rep_ms, which runs on several threads: one byte per pid. */
static unsigned char ctl_seen[4096];

static unsigned char *ctl_seen_of(int pid)
{
    for (int i = 0; i < res_n; i++)
        if (res_pids[i] == pid) return &ctl_seen[i];
    return NULL;
}

/* Send cmd to pid's control thread; its reply goes to rep (if not NULL),
 * and is printed unless quiet. Returns 1 if pid has none (it shares no GPU
 * memory: no socket, and none answered earlier in this run), 0 on "ok",
 * -2 on "busy" (retry), -3 if its library predates cmd, -4 if no reply
 * came within ms (0: cmd's own limit), -1 on error (one that cannot be
 * reached, or whose socket is gone after it answered, too). */
static int ctl_rep_ms(int pid, const char *cmd, char *out, size_t outlen, int quiet, int ms)
{
    if (!pid_is_target(pid)) return -1;  /* lost: never asked anything again */
    struct sockaddr_un a = { .sun_family = AF_UNIX };
    int n = snprintf(a.sun_path + 1, sizeof(a.sun_path) - 1, GPUSHARE_SOCK_FMT, pid);
    socklen_t len = offsetof(struct sockaddr_un, sun_path) + 1 + n;
    int s = socket(AF_UNIX, SOCK_SEQPACKET | SOCK_CLOEXEC, 0);
    if (s < 0) return -1;
    /* "release"/"load" move the saved GPU memory: allow for slow disks.
     * "open" waits at most 2 s for the state lock: a pid silent for longer
     * is stuck or dying, and the restore should fail now. The send timeout
     * also bounds connect(), which waits while pid's accept queue is full. */
    int slow = !strncmp(cmd, "release", 7) || !strncmp(cmd, "load", 4);
    struct timeval tv = { slow ? 3600 : !strcmp(cmd, "open") ? 10 : 120, 0 };
    if (ms > 0) tv.tv_sec = ms / 1000, tv.tv_usec = ms % 1000 * 1000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    unsigned char *seen = ctl_seen_of(pid);
    if (connect(s, (struct sockaddr *)&a, len) != 0) {
        int e = errno;
        close(s);
        int gone = e == ECONNREFUSED || e == ENOENT;
        if (gone && !(seen && __atomic_load_n(seen, __ATOMIC_RELAXED))) return 1;  /* no control socket */
        printf("pid=%d %s: err control socket %s (%s)\n", pid, cmd,
               gone ? "gone after it answered" : e == EAGAIN ? "not accepting" : "cannot be reached", strerror(e));
        return e == EAGAIN && ms > 0 ? -4 : -1;
    }
    /* An abstract name can be bound by anyone in the network namespace:
     * talk only to pid itself (so this tool must run in its pid namespace). */
    struct ucred cr;
    socklen_t cl = sizeof(cr);
    if (getsockopt(s, SOL_SOCKET, SO_PEERCRED, &cr, &cl) != 0 || cr.pid != pid) {
        close(s);
        printf("pid=%d %s: err control socket @" GPUSHARE_SOCK_FMT " is not pid %d's (peer pid %d)\n",
               pid, cmd, pid, pid, cl == sizeof(cr) ? cr.pid : -1);
        return -1;
    }
    TOOL_HOOK("peer", pid);
    /* The identity again, now that the peer is pid: the rank checked
     * above may have exited before connect(), and a process given its
     * number bound the name. One that fails is sent nothing. */
    if (!pid_is_target(pid)) {
        close(s);
        printf("pid=%d %s: err not sent: its identity cannot be verified after connect\n", pid, cmd);
        return -1;
    }
    if (seen) __atomic_store_n(seen, 1, __ATOMIC_RELAXED);
    char rep[GPUSHARE_REPLY_MAX] = "err no reply (timeout)";
    int timed_out = 0;
    if (send(s, cmd, strlen(cmd) + 1, MSG_NOSIGNAL) < 0) {
        timed_out = errno == EAGAIN || errno == EWOULDBLOCK;
        snprintf(rep, sizeof(rep), "err send: %s", strerror(errno));
    } else {
        ssize_t r = recv(s, rep, sizeof(rep) - 1, 0);
        if (r > 0) rep[r] = 0;
        else timed_out = r < 0 && (errno == EAGAIN || errno == EWOULDBLOCK),
             snprintf(rep, sizeof(rep), "err no reply (%s)", r < 0 ? strerror(errno) : "closed");
    }
    close(s);
    if (!quiet || strncmp(rep, "ok", 2)) printf("pid=%d %s: %s\n", pid, cmd, rep);
    if (strncmp(rep, "ok", 2) && strstr(rep, MUST_REPLACE)) __atomic_store_n(&must_replace, 1, __ATOMIC_SEQ_CST);
    if (out) snprintf(out, outlen, "%s", rep);
    if (timed_out) return -4;
    if (!strncmp(rep, "err busy", 8)) return -2;
    if (!strcmp(rep, "err unknown command")) return -3;
    return strncmp(rep, "ok", 2) ? -1 : 0;
}

static int ctl_rep(int pid, const char *cmd, char *out, size_t outlen, int quiet)
{
    int r = ctl_rep_ms(pid, cmd, out, outlen, quiet, 0);
    return r == -4 ? -1 : r;
}

static int ctl(int pid, const char *cmd) { return ctl_rep(pid, cmd, NULL, 0, 0); }

/* Reopen every pid's gates after a failed or abandoned quiesce: each pid,
 * even after one fails (ctl_all would stop there and leave the rest held).
 * Failures are printed by ctl. */
/* Returns how many pids did not resume: their launches stay held. */
static int resume_all(const int *pids, int n)
{
    int bad = 0;
    for (int i = 0; i < n; i++) bad += ctl(pids[i], "resume") < 0;
    return bad;
}

/* Run cmd on every pid that shares GPU memory. Returns the first error
 * (see ctl), otherwise the number of pids that had a control socket. */
static int ctl_all(const int *pids, int n, const char *cmd)
{
    int count = 0;
    for (int i = 0; i < n; i++) {
        int r = ctl(pids[i], cmd);
        if (r < 0) return r;
        count += r == 0;
    }
    return count;
}

struct ctl_job { int pid; const char *cmd; int r; };

static void *ctl_thread(void *arg)
{
    struct ctl_job *j = arg;
    j->r = ctl(j->pid, j->cmd);
    return NULL;
}

/* ctl_all on every pid at once: for commands that do not talk to peers
 * ("release", "load"), so each process saves/loads its GPU memory in
 * parallel. */
static int ctl_all_par(const int *pids, int n, const char *cmd)
{
    struct ctl_job *j = calloc(n, sizeof(*j));
    pthread_t *t = calloc(n, sizeof(*t));
    int count = 0, err = 0;
    for (int i = 0; i < n; i++) {
        j[i] = (struct ctl_job){ pids[i], cmd, -1 };
        if (pthread_create(&t[i], NULL, ctl_thread, &j[i]) != 0) ctl_thread(&j[i]), t[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        if (t[i]) pthread_join(t[i], NULL);
        if (j[i].r < 0 && !err) err = j[i].r;
        count += j[i].r == 0;
    }
    free(j);
    free(t);
    return err ? err : count;
}

/* Re-create shared mappings in three passes: every process re-creates the
 * GPU memory it saved ("load", all at once), then re-imports (and rejoins
 * its multicast groups) before any binds multicast memory, which blocks
 * until all devices have rejoined. "resume" reopens the launch gate. */
static int fabric_exchange(const int *pids, int n, char *remap, size_t len);
static int local_exchange(const int *pids, int n, char *remap, size_t len);
static char local_dir[32];  /* local_exchange's directory, removed after "remap" */

/* Tell every process the host NUMA node and the PCI bus ID of each GPU it
 * now has, by the GPU's UUID and, with --gpu-map, by the UUID of the GPU
 * it replaces: inside a process restored onto other GPUs the driver still
 * describes the GPUs captured (see "numa" and "gpubus" in gpushare.c).
 * Best effort: a library without them (an older capture) answers "err
 * unknown command" and loads as before; without "gpubus" its RDMA devices
 * are not matched by position. */
static void send_numa(const int *pids, int n)
{
    CUuuid now[MAX_GPUS], old[MAX_GPUS];
    int n_now = visible_gpus(now, MAX_GPUS), n_old = 0;
    if (n_now <= 0) return;
#if CUDA_VERSION >= 13000
    FILE *fp = gpu_map_file ? fopen(gpu_map_file, "r") : NULL;
    char line[128];
    while (fp && n_old < n_now && fgets(line, sizeof(line), fp))
        if (parse_uuid(line, &old[n_old]) == 0) n_old++;
    if (fp) fclose(fp);
#endif
    for (int i = 0; i < n_now; i++) {
        CUdevice d;
        int node = -1;
        char bus[32] = "";
        if (fn_dev_get(&d, i) != CUDA_SUCCESS) continue;
        if (!fn_dev_attr || fn_dev_attr(&node, CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID, d) != CUDA_SUCCESS) node = -1;
        if (!fn_dev_bus || fn_dev_bus(bus, sizeof(bus), d) != CUDA_SUCCESS) bus[0] = 0;
        for (int k = 0; k < (i < n_old ? 2 : 1); k++) {
            /* A GPU now that is also a GPU replaced (another position in
             * the map): its UUID is that old one's key, which the process
             * restored from the map looks up. Sent once, as the old one:
             * "numa" and "gpubus" keep the last write by UUID. */
            int also_old = 0;
            for (int j = 0; !k && j < n_old && !also_old; j++) also_old = !memcmp(now[i].bytes, old[j].bytes, 16);
            if (also_old) continue;
            const unsigned char *b = (const unsigned char *)(k ? old[i] : now[i]).bytes;
            char hex[33], cmd[96];
            for (int j = 0; j < 16; j++) snprintf(hex + 2 * j, 3, "%02x", b[j]);
            for (int p = 0; node >= 0 && p < n; p++) {
                snprintf(cmd, sizeof(cmd), "numa %s %d", hex, node);
                ctl(pids[p], cmd);
            }
            for (int p = 0; bus[0] && p < n; p++) {
                snprintf(cmd, sizeof(cmd), "gpubus %s %.31s", hex, bus);
                ctl(pids[p], cmd);
            }
        }
    }
}

/* NVSNAP_GPUSHARE_RESUME_DIAG (see the top). Best effort: an older
 * libnvsnap_gpushare answers "err unknown command" and resumes as before. */
static void resume_diag(const int *pids, int n)
{
    const char *d = getenv("NVSNAP_GPUSHARE_RESUME_DIAG");
    if (!d || !*d) return;
    int is_delay = !strncmp(d, "delay:", 6), delay = is_delay ? atoi(d + 6) : 0;
    char cmd[32];
    snprintf(cmd, sizeof(cmd), "touch %.16s", is_delay ? "none" : d);
    for (int i = 0; i < n; i++) ctl(pids[i], cmd);
    if (delay > 0) {
        printf("resume diag: waiting %d s before the threads run\n", delay);
        sleep(delay);
    }
}

static int remap_all(const int *pids, int n)
{
    char load[512] = "load", remap[600] = "remap";
    send_numa(pids, n);
    if (cache_dir) snprintf(load, sizeof(load), "load %s", cache_dir);
    if (fabric_dir) {  /* a previous cycle's lists (unlink never follows a symlink) */
        char p[512];
        snprintf(p, sizeof(p), "%s/in", fabric_dir);
        unlink(p);
        snprintf(p, sizeof(p), "%s/out", fabric_dir);
        unlink(p);
    }
    int r = ctl_all_par(pids, n, load);
    if (r >= 0 && fabric_dir) r = fabric_exchange(pids, n, remap, sizeof(remap));
    else if (r >= 0) r = local_exchange(pids, n, remap, sizeof(remap));
    if (r >= 0) r = ctl_all(pids, n, remap);
    if (local_dir[0]) {
        char p[64];
        snprintf(p, sizeof(p), "%s/out", local_dir);
        unlink(p);
        if (rmdir(local_dir) != 0) fprintf(stderr, "%s: %s (left behind)\n", local_dir, strerror(errno));
        local_dir[0] = 0;
    }
    if (r >= 0 && (hold_gate || sync_gate)) r = resume_held(pids, n);
    else if (r >= 0) r = ctl_all(pids, n, "resume");
    if (r >= 0) resume_diag(pids, n);
    return r;
}

/* --hold-gate: "resume hold" each pid; a library that predates it resumes
 * and opens its gate at once, as before ("open" comes later, from another
 * process: no lease on this one). --sync-open: "resume hold lease", which
 * takes this tool's lease on the held launches in the same request, so
 * that they are never held without one: this tool's death opens them. A
 * library without it, or one that could not take the lease ("no lease":
 * it let the launches through), is resumed without the hold and counts as
 * not synced (held_fallback). A separate "resume hold" then "lease" would
 * leave the launches held with no lease between the two. */
static int resume_held(const int *pids, int n)
{
    int count = 0;
    for (int i = 0; i < n; i++) {
        char rep[GPUSHARE_REPLY_MAX] = "";
        int r;
        if (sync_gate) {
            r = ctl_rep(pids[i], "resume hold lease", rep, sizeof(rep), 0);
            if (r == -3) r = ctl(pids[i], "resume"), held_fallback += r == 0;
            else if (r == 0 && strstr(rep, "no lease")) held_fallback++;
        } else {
            r = ctl(pids[i], "resume hold");
            if (r == -3) r = ctl(pids[i], "resume"), held_fallback += r == 0;
        }
        if (r < 0) return r;
        count += r == 0;
    }
    return count;
}

/* open: after resume --hold-gate, let every pid's launches through, all at
 * once, so that a pid that does not answer holds no other. A library that
 * predates "open" opened its gate at resume. */
static int open_all(const int *pids, int n)
{
    struct ctl_job *j = calloc(n, sizeof(*j));
    pthread_t *t = calloc(n, sizeof(*t));
    int bad = 0;
    for (int i = 0; i < n; i++) {
        j[i] = (struct ctl_job){ pids[i], "open", -1 };
        if (pthread_create(&t[i], NULL, ctl_thread, &j[i]) != 0) ctl_thread(&j[i]), t[i] = 0;
    }
    for (int i = 0; i < n; i++) {
        if (t[i]) pthread_join(t[i], NULL);
        if (j[i].r < 0 && j[i].r != -3) bad++;
    }
    free(j);
    free(t);
    return bad ? -1 : 0;
}

/* NCCL's verbs (libnvsnap_ibv.so) and UCX (NIXL): queue pairs, keys and
 * UCX worker addresses have new values after "load", and their peers here
 * need them. Without --fabric-map the peers are all among pids: merge
 * their lists into a directory of the workload's user (they write their
 * parts) and pass the merged list to "remap" at once. Nothing to do when
 * no pid has NCCL's verbs open or uses UCX (an older library answers "err
 * unknown command"). */
static int local_exchange(const int *pids, int n, char *remap, size_t len)
{
    char rep[GPUSHARE_REPLY_MAX];
    int any = 0;
    for (int i = 0; i < n && !any; i++) {
        /* Skip an absent shim and commands an older shim lacks.
         * A failed count must not let a rank resume without its map. */
        const char *probes[] = { "ibv", "ucx" };
        for (int k = 0; k < 2 && !any; k++) {
            int r = ctl_rep(pids[i], probes[k], rep, sizeof(rep), 1);
            if (r == 1) break;
            if (r == -3) continue;
            char kind[4];
            int d;
            if (r < 0 || sscanf(rep, "ok %3s %d", kind, &d) != 2 || strcmp(kind, probes[k]) || d < 0) {
                fprintf(stderr, "pid=%d: cannot determine whether %s needs a local exchange\n", pids[i], probes[k]);
                return -1;
            }
            any = d > 0;
        }
    }
    if (!any) return 0;
    char path[64];
    struct stat st;
    snprintf(local_dir, sizeof(local_dir), "/tmp/nvsnap-ibv-XXXXXX");
    snprintf(path, sizeof(path), "/proc/%d", pids[0]);
    if (!mkdtemp(local_dir) || stat(path, &st) != 0 || chown(local_dir, st.st_uid, st.st_gid) != 0) {
        fprintf(stderr, "%s: %s\n", local_dir, strerror(errno));
        return -1;
    }
    const char *saved = fabric_dir;
    fabric_dir = local_dir;
    int r = fabric_exchange(pids, n, remap, len);
    fabric_dir = saved;
    return r;
}

/* Multi-node NVLink: memory shared across nodes is imported by fabric
 * handle, and fabric handles change across a restore. After "load", every
 * process has exported its shared memory again: collect old -> new into
 * DIR/out, then wait for DIR/in, the lists of all nodes merged by whoever
 * drives the nodes, and pass it to "remap". */
static int fabric_exchange(const int *pids, int n, char *remap, size_t len)
{
    char in[512], out[512], part[600], name[32], cmd[700], buf[4096];
    snprintf(in, sizeof(in), "%s/in", fabric_dir);
    snprintf(out, sizeof(out), "%s/out", fabric_dir);
    /* The session directory belongs to the workload's user, and this tool
     * is often root: every name in it is opened relative to the directory
     * and never through a symlink the workload planted. */
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) { fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno)); return -1; }
    unlinkat(dfd, "out.tmp", 0);
    int ofd = openat(dfd, "out.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    FILE *o = ofd < 0 ? NULL : fdopen(ofd, "w");
    if (!o) {
        fprintf(stderr, "%s/out.tmp: %s\n", fabric_dir, strerror(errno));
        if (ofd >= 0) close(ofd);
        close(dfd);
        return -1;
    }
    long long nh = 0;
    for (int i = 0; i < n; i++) {
        snprintf(name, sizeof(name), "out.%d", pids[i]);
        snprintf(part, sizeof(part), "%s/%s", fabric_dir, name);
        snprintf(cmd, sizeof(cmd), "fabmap %s", part);
        char rep[GPUSHARE_REPLY_MAX];
        int r = ctl_rep(pids[i], cmd, rep, sizeof(rep), 0);
        if (r == 1) continue;  /* no control socket, no part */
        if (!r) {
            /* Even a rank with zero rows writes a regular file. Never
             * publish a partial exchange, or block on a substituted FIFO. */
            int pfd = openat(dfd, name, O_RDONLY | O_NONBLOCK | O_NOFOLLOW | O_CLOEXEC);
            struct stat st;
            FILE *f = pfd >= 0 && !fstat(pfd, &st) && S_ISREG(st.st_mode) ? fdopen(pfd, "r") : NULL;
            if (!f) {
                if (pfd >= 0) close(pfd);
                r = -1;
            } else {
                /* Old shims reported just handles, then also verbs.
                 * A clean EOF alone does not prove every row made it. */
                long long handles = 0, verbs = 0, ucx = 0, before = nh;
                int end = 0, complete = 1;
                sscanf(rep, "ok %10lld fabric handle(s)%n, %10lld verbs line(s)%n, %10lld UCX line(s)%n",
                       &handles, &end, &verbs, &end, &ucx, &end);
                if (!end || rep[end] || handles < 0 || verbs < 0 || ucx < 0) r = -1;
                size_t got;
                while (!r && (got = fread(buf, 1, sizeof(buf), f)) != 0) {
                    if (memchr(buf, 0, got) || fwrite(buf, 1, got, o) != got) { r = -1; break; }
                    for (size_t j = 0; j < got; j++) nh += buf[j] == '\n';
                    complete = buf[got - 1] == '\n';
                }
                if (ferror(f) || !feof(f) || ferror(o) || !complete || nh - before != handles + verbs + ucx) r = -1;
                if (fclose(f)) r = -1;
            }
            if (r) fprintf(stderr, "cannot copy the complete fabric map from %s\n", part);
        }
        unlinkat(dfd, name, 0);
        if (r < 0) {
            fclose(o);
            unlinkat(dfd, "out.tmp", 0);
            close(dfd);
            return -1;
        }
    }
    int r = fclose(o) != 0 || renameat(dfd, "out.tmp", dfd, "out") != 0 ? -1 : 0;
    if (r < 0) fprintf(stderr, "%s: %s\n", out, strerror(errno)), unlinkat(dfd, "out.tmp", 0);
    close(dfd);
    if (r < 0) return -1;
    if (fabric_dir == local_dir) {  /* local_exchange: every peer is here */
        printf("verbs and UCX map: %lld line(s) in %s\n", nh, out);
        snprintf(remap, len, "remap %s", out);
        return 0;
    }
    printf("fabric map: %lld handle(s) in %s; waiting for %s\n", nh, out, in);
    for (int t = 0; access(in, R_OK) != 0; t++) {
        if (t >= 6000) { fprintf(stderr, "no %s after 600 s\n", in); return -1; }
        usleep(100000);
    }
    snprintf(remap, len, "remap %s", in);
    return 0;
}

/* ── suspend / resume ─────────────────────────────────────────────────── */

/* TOOL_HOOK (defined before finish_result): "locked" in suspend and in a
 * resume with no holder, between the run lock and the markers' check
 * under it; "checked" and "send" in signal_holder_locked, after the caller
 * checked the group, and before the signal; "sent" after it, before the
 * reply is read; "mismatch" when the reply read is not this request's;
 * "preflight" in the holder between its state read of a pid and the
 * second read of its start time; "marker" in the holder before each
 * marker is written; "publish" before
 * it publishes a reply; "reported" after it published its last stop or
 * resume reply; "unlink" before it removes the markers after a stop or
 * resume; "stale" before an earlier process's marker is removed;
 * "result" in finish_result, after the run lock is released and before
 * the result line; "signal" in signal_target, before its identity check;
 * "pidfd" in id_pidfd_open, between the open and its identity check;
 * "cuda-tid", "cuda-state", "cuda-lock", "cuda-checkpoint",
 * "cuda-restore", "cuda-unlock" and "cuda-freeze-tid" before the identity
 * check that precedes each driver call naming a pid. TOOL_HOOK_PATH("send",
 * reply): the request's reply file, before the signal. */

#ifndef STATE_DIR /* tests build with their own */
#define STATE_DIR "/tmp/nvsnap-gpu-suspend"
#endif

/* The state directory has a predictable path in /tmp, where another user
 * could create it first and plant symlinks for this tool (often root) to
 * follow. Use it only if it is a directory owned by us that no one else can
 * write to, and open files in it relative to it, never through a symlink. */
static int state_dir(void)
{
    static int fd = -1;
    struct stat st;
    if (fd >= 0) return fd;
    if (mkdir(STATE_DIR, 0700) != 0 && errno != EEXIST) {
        fprintf(stderr, STATE_DIR ": %s\n", strerror(errno));
        return -1;
    }
    int d = open(STATE_DIR, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (d < 0 || fstat(d, &st) != 0 || st.st_uid != geteuid() || (st.st_mode & 077)) {
        fprintf(stderr, STATE_DIR ": not a directory of uid %d with mode 0700 (%s); refusing to use it\n",
                (int)geteuid(), d < 0 ? strerror(errno) : "wrong owner or mode");
        if (d >= 0) close(d);
        return -1;
    }
    return fd = d;
}

/* Name of pid's state file in the state directory. */
static void state_path(char *buf, size_t len, int pid, const char *ext)
{
    snprintf(buf, len, "%d.%s", pid, ext);
}

static int state_open(const char *name, int flags)
{
    int d = state_dir();
    return d < 0 ? -1 : openat(d, name, flags | O_NOFOLLOW | O_CLOEXEC, 0600);
}

static FILE *state_fopen(const char *name)
{
    int fd = state_open(name, O_RDONLY);
    FILE *fp = fd >= 0 ? fdopen(fd, "r") : NULL;
    if (fd >= 0 && !fp) close(fd);
    return fp;
}

/* 0 if name is gone from STATE_DIR (also: it was not there), -1 if it
 * may still be there (printed). */
static int state_unlink(const char *name)
{
    int d = state_dir();
    if (d >= 0 && (unlinkat(d, name, 0) == 0 || errno == ENOENT)) return 0;
    fprintf(stderr, "cannot remove %s/%s: %s\n", STATE_DIR, name, d < 0 ? "no state directory" : strerror(errno));
    return -1;
}

/* pid's start time (/proc/PID/stat field 22), as pid reads it (see
 * timens_read): 0, or -1 when it cannot be read. With the pid, it names
 * one process: a pid number is reused. */
static int pid_start(int pid, unsigned long long *start)
{
    char path[64], buf[1024];
    char ns[64];
    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    snprintf(ns, sizeof(ns), "/proc/%d/ns/time", pid);
    ssize_t k = timens_read(pid, ns, path, buf, sizeof(buf));
    if (k < 0) return -1;
    if (k == 0) {
        FILE *fp = fopen(path, "re");
        if (!fp) return -1;
        k = fgets(buf, sizeof(buf), fp) ? 1 : -1;
        fclose(fp);
    }
    char *p = k > 0 ? strrchr(buf, ')') : NULL;
    /* After the command: state (field 3) ... starttime (field 22). */
    return p && sscanf(p + 1, " %*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %*u %*u %*d %*d %*d %*d %*d %*d %llu",
                       start) == 1 ? 0 : -1;
}

/* 1 if pid's main thread is stopped: SIGSTOPped (T, after stop) or
 * stopped by a tracer (t, a holder's freeze); 0 if not; -1 if unreadable. */
static int pid_frozen(int pid)
{
    char path[64], buf[512];
    snprintf(path, sizeof(path), "/proc/%d/stat", pid);
    FILE *fp = fopen(path, "re");
    if (!fp) return -1;
    char *p = fgets(buf, sizeof(buf), fp) ? strrchr(buf, ')') : NULL;
    fclose(fp);
    if (!p || p[1] != ' ' || !p[2]) return -1;
    return p[2] == 'T' || p[2] == 't';
}

/* pid's holder marker, "<holder pid> <holder start> <pid's start>
 * <members>" (members: how many pids its holder froze): 1 if there is one
 * for this process, with *holder, *hstart and *members (all 0 if the
 * marker cannot be read: it still counts); 0 if none, or one an earlier
 * process with the same pid number left (its start time differs: a
 * restarted container's /tmp): nothing of this process is suspended.
 * Such a marker is removed only by a run that holds pid's run lock
 * (locked): no holder publishes a marker then, so the path still names the
 * file read; without the lock it is left as it is. If it cannot be
 * removed it stays, and counts as a marker that cannot be read (1). A
 * start time that was not known (0) proves nothing. -1 if whether there is
 * one cannot be told (the state directory fails its check; printed). */
static int marker_get(int pid, int *holder, unsigned long long *hstart, int *members, int locked)
{
    char path[256];
    state_path(path, sizeof(path), pid, "holder");
    *holder = 0;
    *hstart = 0;
    *members = 0;
    int d = state_dir();
    if (d < 0) return -1;
    if (faccessat(d, path, F_OK, AT_SYMLINK_NOFOLLOW) != 0) {
        if (errno == ENOENT) return 0;
        fprintf(stderr, "pid=%d: " STATE_DIR "/%s: %s: whether it is held cannot be told\n", pid, path,
                strerror(errno));
        return -1;
    }
    FILE *fp = state_fopen(path);
    unsigned long long tstart = 0, now = 0;
    int h = 0, m = 0, got = fp ? fscanf(fp, "%d %llu %llu %d", &h, hstart, &tstart, &m) : 0;
    if (fp) fclose(fp);
    if (got != 4 || m < 1) {
        *hstart = 0;
        return 1;
    }
    if (tstart && pid_start(pid, &now) == 0 && now != tstart) {
        if (!locked) {
            *hstart = 0;
            return 0;
        }
        TOOL_HOOK("stale", pid);
        int gone = state_unlink(path) == 0;
        fprintf(stderr, "pid=%d: the holder marker is an earlier process's (start %llu, now %llu): %s\n", pid, tstart,
                now, gone ? "removed" : "kept, as a marker that cannot be read");
        if (gone) return 0;
        *hstart = 0;
        return 1;
    }
    *holder = h;
    *members = m;
    return 1;
}

/* Interrupted nonblocking lock attempts must not outlive the request. */
static int try_state_lock(int fd)
{
    for (int i = 0; i < 8; i++) {
        int r = flock(fd, LOCK_EX | LOCK_NB);
        if (!r || errno != EINTR) return r;
    }
    return -1;
}

/* One run at a time may change a pid's CUDA state or freeze it: each pid's
 * STATE_DIR/<pid>.lock, flock'ed. A marker is written only once a suspend
 * succeeded, so without this a second suspend started meanwhile found
 * none, and its failure path unlocked what the first one had locked. The
 * lock is on the open file, which a suspend's holder inherits: it is held
 * for the whole suspend and hold, and goes when the last process holding
 * it exits, killed or not. The file is never removed (two runs would then
 * lock two files). 0, or -1 with the result set: another run holds a pid
 * ("busy"; that pid may be in any state), or the state directory fails
 * its check. The pids are distinct (main refuses a repeated one). */
static int *lock_fds, n_lock_fds;
static int pids_lock(const int *pids, int n)
{
    if (!lock_fds && !(lock_fds = calloc((size_t)n, sizeof(int)))) {
        set_result("refused", "unknown", "internal");
        return -1;
    }
    for (int i = 0; i < n; i++) {
        char path[64];
        state_path(path, sizeof(path), pids[i], "lock");
        if (state_dir() < 0) { set_result("refused", "unknown", "state"); return -1; }
        int fd = state_open(path, O_RDWR | O_CREAT);
        if (fd < 0) {  /* the directory passed its check: out of fds, or of space */
            fprintf(stderr, "pid=%d: " STATE_DIR "/%s: %s\n", pids[i], path, strerror(errno));
            set_result("refused", "unknown", "internal");
            return -1;
        }
        if (try_state_lock(fd) != 0) {
            int e = errno;
            close(fd);
            fprintf(stderr, "pid=%d: another run of this tool is suspending, holding or changing it (" STATE_DIR
                    "/%s: %s): refused\n", pids[i], path, e == EWOULDBLOCK ? "locked" : strerror(e));
            set_result("refused", "unknown", e == EWOULDBLOCK ? "busy" : "internal");
            return -1;
        }
        /* Kept open until this run (or the holder it forks) exits, or
         * pids_unlock. */
        lock_fds[n_lock_fds++] = fd;
    }
    return 0;
}

/* The run lock goes, before a holder reports its last result: a run the
 * caller starts on reading it must not find the pids busy. */
static void pids_unlock(void)
{
    for (int i = 0; i < n_lock_fds; i++) close(lock_fds[i]);
    n_lock_fds = 0;
}

/* 0 once text is name's whole content, -1 otherwise (errno set). */
static int write_file(const char *name, const char *text)
{
    int fd = state_open(name, O_WRONLY | O_CREAT | O_TRUNC);
    if (fd < 0) return -1;
    size_t len = strlen(text);
    ssize_t w = write(fd, text, len);
    int e = w < 0 ? errno : EIO;
    if (close(fd) != 0 && w == (ssize_t)len) return -1;
    if (w == (ssize_t)len) return 0;
    errno = e;
    return -1;
}

/* Wait until every thread of pid is in stopped state ('T'). */
static int wait_all_stopped(int pid)
{
    char path[64], stat[512];
    snprintf(path, sizeof(path), "/proc/%d/task", pid);
    for (int tries = 0; tries < 100; tries++) {
        int running = 0;
        DIR *d = opendir(path);
        if (!d) return -1;
        struct dirent *e;
        while ((e = readdir(d)) != NULL) {
            if (e->d_name[0] == '.') continue;
            char sp[384];
            snprintf(sp, sizeof(sp), "%s/%s/stat", path, e->d_name);
            FILE *fp = fopen(sp, "r");
            if (!fp) continue;
            /* state is the field after "(comm)" */
            if (fgets(stat, sizeof(stat), fp)) {
                char *p = strrchr(stat, ')');
                if (p && p[1] == ' ' && p[2] != 'T' && p[2] != 't') running++;
            }
            fclose(fp);
        }
        closedir(d);
        if (!running) return 0;
        usleep(10000);
    }
    fprintf(stderr, "pid=%d: threads still running after SIGSTOP\n", pid);
    return -1;
}

/* A process's CLOCK_MONOTONIC offset (its time namespace's), in ns. */
static int mono_offset(const char *pid, long long *ns)
{
    char path[64], name[32];
    long long sec, nsec;
    snprintf(path, sizeof(path), "/proc/%s/timens_offsets", pid);
    FILE *f = fopen(path, "re");
    if (!f) return -1;
    int r = -1;
    while (r < 0 && fscanf(f, "%31s %lld %lld", name, &sec, &nsec) == 3)
        if (strcmp(name, "monotonic") == 0) *ns = sec * 1000000000LL + nsec, r = 0;
    fclose(f);
    return r;
}

/* --clock-at: how far pid's CLOCK_MONOTONIC is from clock_at now, in ns
 * (as CRIU's timens_wait_dumped_clocks: ours, less our offset, plus its). */
static int clock_behind(int pid, long long *ns)
{
    char p[16];
    long long self, its;
    struct timespec ts;
    snprintf(p, sizeof(p), "%d", pid);
    if (mono_offset("self", &self) < 0 || mono_offset(p, &its) < 0) {
        fprintf(stderr, "pid=%d --clock-at: timens_offsets: %s\n", pid, strerror(errno));
        return -1;
    }
    clock_gettime(CLOCK_MONOTONIC, &ts);
    *ns = clock_at - (ts.tv_sec * 1000000000LL + ts.tv_nsec - self + its);
    return 0;
}

static void wait_clock(int pid)
{
    long long d;
    if (clock_behind(pid, &d) < 0) return;  /* checked before the freeze */
    printf("pid=%d clock %.3fs %s the dump\n", pid, (d < 0 ? -d : d) / 1e9, d > 0 ? "behind" : "past");
    if (d <= 0) return;
    struct timespec w = { d / 1000000000LL, d % 1000000000LL };
    while (nanosleep(&w, &w) != 0 && errno == EINTR) {}
}

/* Resume without a holder: pids are CHECKPOINTED and possibly SIGSTOPped
 * (after stop + CRIU restore). Freeze everything but the restore threads,
 * SIGCONT, restore + unlock, thaw. */
static int open_synced(const int *pids, int n);

static int resume_unheld(const int *pids, int n)
{
    /* Each pid's identity (start time) and a pidfd, before anything is
     * done: every CUDA call and signal below checks it again just before
     * (pid_is_target), and SIGCONT / SIGSTOP go only through the pidfd. */
    int tr = targets_record(pids, n, 1);
    if (tr < 0) {
        int unk = tr == -2 || ids_lost();  /* not checked, or lost: where it is is not known */
        set_result("refused", unk ? "unknown" : "suspended", unk ? "state" : "internal");
        return -1;
    }
    if (load_api(pids, n) < 0) { set_result("refused", "suspended", "cuda"); return -1; }
    sync_gate = fabric_dir && sync_open_ms;
    long long d;
    if (clock_at >= 0 && clock_behind(pids[0], &d) < 0) { set_result("refused", "suspended", "clock"); return -1; }
    struct frozen *fz = calloc(n, sizeof(*fz));
    int rc = -1;
    set_result("failed", "suspended", "freeze");
    for (int i = 0; i < n; i++)
        if (freeze_pid(pids[i], &fz[i], 0) < 0) goto out;
    for (int i = 0; i < n; i++)
        if (signal_target(pids[i], SIGCONT) < 0) goto out;
    for (int i = 0; i < n; i++)  /* wait for SIGCONT to reach the restore thread */
        for (int t = 0; t < 500 && is_stopped(pids[i]) > 0; t++) usleep(10000);
    for (int i = 0; i < n; i++)
        if (own_check(pids[i], &fz[i]) < 0) goto out;
    set_result("failed", "suspended", "restore");
    if (full_restore(pids, n) < 0) goto out;
    if (remap_all(pids, n) < 0) {
        set_result("failed", "suspended", "remap");
        /* Restored and unlocked, but shared mappings are missing: running
         * would fault on them. Stay frozen; re-run resume (unless a
         * process must be replaced: then no re-run can help). A pid not
         * stopped again runs without them: unknown. */
        for (int i = 0; i < n; i++)
            if (signal_target(pids[i], SIGSTOP) < 0) set_result("failed", "unknown", "remap");
        thaw_all(fz, n);
        fprintf(stderr, "remap failed; pids left SIGSTOPped%s\n",
                __atomic_load_n(&must_replace, __ATOMIC_SEQ_CST) ? REPLACE_NOTE : "");
        free(fz);
        return -1;
    }
    rc = 0;
out:
    if (rc == 0) {
        if (clock_at >= 0) wait_clock(pids[0]);  /* every pid is in one time namespace */
        thaw_all(fz, n);
        printf("thawed all pids\n");
        /* --sync-open: the pids run, their launches held until every node
         * has resumed. A pid that then fails to open is not CHECKPOINTED,
         * but may be held for good: the resume fails. */
        if (sync_gate && open_synced(pids, n) < 0) {
            set_result("failed", "suspended", "open");
            fprintf(stderr, "resumed, but not every pid's GPU launches were let through (open failed above)\n");
            rc = -1;
        }
    } else {
        /* Do not let CHECKPOINTED threads run: leave them stopped. A pid
         * that cannot be stopped again (lost, or its pidfd fails) may run:
         * unknown. */
        for (int i = 0; i < n; i++)
            if (signal_target(pids[i], SIGSTOP) < 0) set_result("failed", "unknown", res_class);
        thaw_all(fz, n);
        fprintf(stderr, "resume failed; pids left SIGSTOPped%s\n",
                __atomic_load_n(&must_replace, __ATOMIC_SEQ_CST) ? REPLACE_NOTE : " (re-run resume)");
    }
    free(fz);
    return rc;
}

/* "void <restore tid>" to pid, whose threads f froze: after a successful
 * "release" the shim points the app's copies of its exported fds at
 * /dev/null (they pinned the memory "release" freed, and CRIU cannot dump
 * them), then its keeper thread drops its references and exits. The shim
 * refuses unless the app's threads are frozen. 0 if done or if pid has no
 * control socket; -1 otherwise (printed; void_probe has refused a library
 * that does not know "void" before any release). */
/* "err unkept ..." comes only from the shim's unarmed "void" (nothing
 * released since the last one: it refuses as "quiesce" would, on an object
 * whose handoff to the keeper failed, such as a verbs file opened after
 * "quiesce"). In a rollback (rollback set) nothing of that pid needs
 * voiding, so the rollback goes on, as on "ok not released"; after a
 * successful release the shim is armed and never answers it. */
static int void_unarmed_refusal(const char *rep) { return !strncmp(rep, "err unkept ", 11); }
static int void_pid(int pid, const struct frozen *f, int rollback)
{
    char cmd[32], rep[GPUSHARE_REPLY_MAX] = "";
    snprintf(cmd, sizeof(cmd), "void %d%s", f->keep, rollback ? " rollback" : "");
    int r = ctl_rep(pid, cmd, rep, sizeof(rep), 0);
    if (r == 0 || r == 1 || (rollback && void_unarmed_refusal(rep))) return 0;
    /* Voided, keeper gone, but RDMA left that the dump cannot take (R2):
     * the capture rolls back. */
    return !strncmp(rep, GPUSHARE_RDMA_LEFT, strlen(GPUSHARE_RDMA_LEFT)) ? -2 : -1;
}

/* Quiesced, before the memory guard, the vote and any "release": every
 * pid's library must know "void" and its keeper must be fit (the shim
 * checks it: none needed, none possible here, or up and answering), or
 * the app's copies of its exported fds could not be made safe after the
 * release. Unarmed (nothing released since the last "void"), the shim
 * answers "ok not released" and changes nothing. -2 on a busy answer (the
 * caller tries again, as after a busy quiesce); -1 on any other answer
 * (printed: refused, so the caller falls back to the cache directory). */
static int void_probe(const int *pids, int n)
{
    for (int i = 0; i < n; i++) {
        char rep[GPUSHARE_REPLY_MAX] = "";
        int c = ctl_rep(pids[i], "void 0", rep, sizeof(rep), 1);
        if (c > 0 || (c == 0 && !strcmp(rep, "ok not released"))) continue;  /* no library, or fit */
        if (c == -2) return -2;  /* busy ("err busy (keeper: ...)"): as a busy quiesce, tried again */
        if (c == -3)
            printf("refused: pid=%d's libnvsnap_gpushare does not know \"void\", so the app's copies of its "
                   "exported fds cannot be made safe for a checkpoint; resumed, not captured (replace the pod to "
                   "load the current library)\n", pids[i]);
        else
            printf("refused: pid=%d's \"void\" probe: %s; the app's copies of its exported fds could not be made "
                   "safe after a release; resumed, not captured\n", pids[i], rep[0] ? rep : "no answer");
        return -1;
    }
    return 0;
}

/* After a failed "release" or lock, before the rollback: freeze each pid,
 * "void" it even after a partial release, thaw. A pid that cannot be
 * frozen is asked unfrozen: that does only for one that has nothing to
 * void. -1 on the first failure (printed): its
 * copies may be half voided, so the rollback must not run. */
static int void_all(const int *pids, int n)
{
    for (int i = 0; i < n; i++) {
        struct frozen f = { 0 };
        int fr = freeze_pid(pids[i], &f, 1), r = fr < 0 ? -1 : void_pid(pids[i], &f, 1);
        thaw(&f);
        if (fr < 0) {
            /* Without a freeze the shim refuses to void even a partial
             * release. An unarmed one answers "ok not released". */
            char rep[GPUSHARE_REPLY_MAX] = "";
            int c = ctl_rep(pids[i], "void 0 rollback", rep, sizeof(rep), 0);
            r = c == 1 || (c == 0 && !strcmp(rep, "ok not released")) || void_unarmed_refusal(rep) ? 0 : -1;
        }
        if (r == -1) return -1;  /* -2, RDMA left (R2): voided all the same, and this is a rollback */
    }
    return 0;
}

#define VOID_FAILED "suspend failed and so did the rollback: \"void\" failed (above), so the app's copies of " \
                    "its exported fds may be half voided; not rolled back, the workload stays released (and " \
                    "locked, if it was) (replace it)\n"

/* Before any rollback after a successful "release" (shared): void_all,
 * as after a failed release or lock. -1 (printed, result set: a failed
 * rollback) if it neither voided every pid nor confirmed that a pid it
 * could not freeze released nothing: the rollback must not run. */
static int void_before_undo(const int *pids, int n, int shared)
{
    if (!shared || void_all(pids, n) == 0) return 0;
    fprintf(stderr, VOID_FAILED);
    set_result("failed", "unknown", "rollback");
    return -1;
}

/* Holder: runs in the background, owns the ptrace freeze. */
/* A suspend failed: undo the driver lock or checkpoint (locked), then
 * what "release" dropped (shared), and say whether the workload runs. The
 * result is outcome (refused or failed) at step cls once rolled back; a
 * rollback that fails leaves the workload suspended. The text stays for
 * callers that predate the result line (the agent matches "and so did the
 * rollback"). */
static void undo(const int *pids, int n, int locked, int shared, const char *outcome, const char *cls)
{
    int bad = locked ? rollback(pids, n) : 0;
    /* --sync-open: the other nodes may roll back too, each binding its
     * share of the multicast memory at its resume after its own handle
     * list came: hold the launches until every node has (open_synced). */
    sync_gate = shared && sync_open_ms;
    if (shared && remap_all(pids, n) < 0) bad++;
    else if (sync_gate && open_synced(pids, n) < 0) bad++;
    if (bad) fprintf(stderr, "suspend failed and so did the rollback: the workload may be stuck (errors above)\n");
    else fprintf(stderr, "suspend failed; rolled back, the workload runs as before\n");
    if (bad) set_result("failed", "suspended", "rollback");
    else set_result(outcome, "resumed", cls);
}

/* Multi-node NVLink: a node that releases memory while another still runs
 * kernels that read it crashes those kernels, and a node's in-flight
 * collectives wait for the ranks other nodes hold. So each attempt to
 * quiesce is a vote: write DIR/q ("<attempt> ok" or "<attempt> busy") and
 * wait for DIR/d, written by whoever drives the nodes once every node has
 * voted: "<attempt> go" if all are quiesced, else "<attempt> retry", or
 * "<attempt> abort" once the session cannot succeed (a node is gone, or the
 * driver's quiesce deadline passed: it keeps the nodes' deadline, so they
 * stop at the same attempt). Returns 1 for go, 0 for retry, -1 on abort or
 * when deadline (now_ms() time) passes with no verdict.
 *
 * A node that gives up at its deadline first takes back an "ok" vote: left
 * in DIR/q, a late driver could still count it and send "go" to the other
 * nodes, which would release while this one rolls back. It then waits a
 * while for a verdict the driver may already be sending: a "go" decided
 * before the vote was taken back is followed, not rolled back. The wait
 * covers a delivery the driver retries for a while (an agent unreachable
 * for a moment); it ends as soon as any verdict arrives. */
static double now_ms(void);

#define VOTE_WITHDRAW_MS 20000  /* the driver retries a verdict each poll: every 200 ms to an agent that
                                  * refuses, about every 20 s to one that does not answer */

/* The session directory belongs to the workload's user, and this tool is
 * often root: the vote is written relative to the directory, to a file it
 * creates itself, never through a symlink the workload planted. */
static int write_vote(int dfd, int attempt, int quiesced)
{
    char line[64];
    int len = snprintf(line, sizeof(line), "%d %s\n", attempt, quiesced ? "ok" : "busy");
    unlinkat(dfd, "q.tmp", 0);
    int fd = openat(dfd, "q.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    struct stat mine, published;
    int ok = fd >= 0 && write(fd, line, len) == len && fstat(fd, &mine) == 0;
    if (ok && renameat(dfd, "q.tmp", dfd, "q") != 0) ok = 0;
    /* The workload may swap q.tmp between the write and the rename: the
     * vote counts only if DIR/q is the file written here. */
    if (ok && (fstatat(dfd, "q", &published, AT_SYMLINK_NOFOLLOW) != 0 ||
               published.st_dev != mine.st_dev || published.st_ino != mine.st_ino)) {
        errno = EEXIST;
        ok = 0;
    }
    if (fd >= 0 && close(fd) != 0) ok = 0;
    if (!ok) {
        fprintf(stderr, "%s/q: %s\n", fabric_dir, strerror(errno));
        unlinkat(dfd, "q.tmp", 0);
        return -1;
    }
    return 0;
}

/* Reads the verdict in DIR/d: non-blocking, and a regular file only (the
 * workload could put a FIFO there). Anything else is no verdict yet. */
static void read_verdict(int dfd, int *attempt, char verdict[16])
{
    char line[64];
    struct stat st;
    int fd = openat(dfd, "d", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
    if (fd >= 0 && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))) close(fd), fd = -1;
    if (fd < 0) return;
    ssize_t r = read(fd, line, sizeof(line) - 1);
    close(fd);
    line[r > 0 ? r : 0] = 0;
    sscanf(line, "%d %15s", attempt, verdict);
}

static int node_vote_in(int dfd, const char *d, int attempt, int quiesced, double deadline)
{
    if (write_vote(dfd, attempt, quiesced) < 0) return -1;
    int withdrawn = 0;
    for (;;) {
        int a = -1;
        char verdict[16] = "";
        read_verdict(dfd, &a, verdict);
        if (a == attempt) {
            if (!strcmp(verdict, "abort")) {
                printf("quiesce: the vote was aborted at attempt %d: rolling back\n", attempt);
                return -1;
            }
            if (!strcmp(verdict, "go") && withdrawn)
                printf("quiesce: \"go\" for attempt %d came after the deadline, before the vote was taken back: "
                       "going on\n", attempt);
            /* A "retry" after the deadline: the caller rolls back. */
            return !strcmp(verdict, "go");
        }
        if (now_ms() >= deadline) {
            if (withdrawn || !quiesced) break;
            if (write_vote(dfd, attempt, 0) < 0) return -1;
            withdrawn = 1;
            deadline = now_ms() + VOTE_WITHDRAW_MS;
        }
        usleep(100000);
    }
    fprintf(stderr, "no verdict in %s for attempt %d by the deadline\n", d, attempt);
    return -1;
}

static int node_vote(int attempt, int quiesced, double deadline)
{
    char d[512];
    snprintf(d, sizeof(d), "%s/d", fabric_dir);
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) {
        fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno));
        return -1;
    }
    int r = node_vote_in(dfd, d, attempt, quiesced, deadline);
    close(dfd);
    return r;
}

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

/* Bring the held ranks (see "hold" in gpushare.c) to a point where all
 * have drained at once, then quiesce them: while any rank is busy, let one
 * held launch through on each drained one. A drained rank has seen every
 * collective it launched complete, so it is behind or level with every
 * peer, and one launch at a time never takes it past them. nudge: these
 * ranks had all drained but another node's had not (they wait for these):
 * let one launch through on each first. Returns what ctl_all returns for
 * "quiesce", -2 if they did not all drain (a busy rank waits for another
 * node, or for work the gate does not hold), -1 on error. Its polls and
 * steps share its 10 s: a rank that stops answering ends it as busy then,
 * so that the other ranks are not held past the vote while one request
 * waits out its own limit. The final "quiesce" keeps its own. */
#define CATCH_UP_MS 10000
static int catch_up(const int *pids, int n, int nudge)
{
    char rep[GPUSHARE_REPLY_MAX];
    int *st = calloc(n, sizeof(*st));  /* -2 busy, -1 no control socket, else launches held */
    double t0 = now_ms(), last = t0;
    int steps = 0, r = -2;
    for (;;) {
        int busy = 0, err = 0;
        for (int i = 0; i < n && !err; i++) {
            int left = (int)(t0 + CATCH_UP_MS - now_ms());
            int c = left <= 0 ? -4 : ctl_rep_ms(pids[i], "poll", rep, sizeof(rep), 1, left);
            if (c == 1) st[i] = -1;
            else if (c < 0) err = c;
            else if (sscanf(rep, "ok idle %d", &st[i]) != 1) st[i] = -2, busy++;
        }
        if (err == -4) break;  /* out of time: busy */
        if (err) { r = err; break; }
        /* One at a time: a quiescing process asks its peers' control
         * threads about imports it has not matched yet ("whose"). */
        if (!busy && !nudge) { r = ctl_all(pids, n, "quiesce"); break; }
        int stepped = 0;
        for (int i = 0; i < n && !err; i++) {
            if (st[i] <= 0) continue;
            int left = (int)(t0 + CATCH_UP_MS - now_ms());
            int c = left <= 0 ? -4 : ctl_rep_ms(pids[i], "step", rep, sizeof(rep), 1, left);
            if (c < 0) err = c;
            else stepped += !strcmp(rep, "ok stepped");
        }
        if (err == -4) break;
        if (err) { r = err; break; }
        nudge = 0;
        double t = now_ms();
        if (stepped) steps += stepped, last = t;
        else if (t - last > 2000) break;  /* stuck */
        else usleep(1000);
        if (t - t0 > CATCH_UP_MS) break;
    }
    printf("catch-up: %d launch(es) let through in %.0f ms: %s\n", steps, now_ms() - t0,
           r >= 0 ? "quiesced" : r == -2 ? "busy" : "failed");
    free(st);
    return r;
}

/* Wait for the next whole second of the wall clock at least 300 ms away.
 * Nodes that read a verdict at about the same time hold their ranks at the
 * same instant, so the ranks of one node are not far ahead of another's. */
static void wait_slot(void)
{
    struct timespec t;
    clock_gettime(CLOCK_REALTIME, &t);
    t.tv_sec += t.tv_nsec >= 700000000L ? 2 : 1;
    t.tv_nsec = 0;
    while (clock_nanosleep(CLOCK_REALTIME, TIMER_ABSTIME, &t, NULL) == EINTR) {}
}

/* Attempts in a row that keep the ranks held (catching up across nodes)
 * before all are let go and held again at a common instant. */
#define HOLD_ROUNDS 8

#define SYNC_OPEN_UNSYNCED "GPU launches let through before every node resumed"

/* --sync-open: after resume_unheld resumed the pids with their launches held,
 * report this node resumed (DIR/resumed, "<token>") and let the launches
 * through once the driver answers "<token> open" in DIR/o, or anyway on
 * "<token> abort" or after sync_open_ms with no answer (see the top). The
 * token, this tool's pid and round, keeps a verdict for another tool or
 * round from counting; a verdict left from one is removed first. DIR
 * belongs to the workload's user: every name is opened relative to it,
 * never through a symlink. Returns what open_all returns. */
static int sync_round;
static int open_synced(const int *pids, int n)
{
    char tok[32], line[96], why[160] = "", t[32], v[16];
    snprintf(tok, sizeof(tok), "%d-%d", (int)getpid(), sync_round++);
    int got = 0;  /* 1 open, -1 abort */
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) snprintf(why, sizeof(why), "%s: %s", fabric_dir, strerror(errno));
    if (dfd >= 0) {
        if (unlinkat(dfd, "o", 0) != 0 && errno != ENOENT)
            fprintf(stderr, "%s/o: %s (a verdict left there is ignored: its token is not this one)\n", fabric_dir, strerror(errno));
        unlinkat(dfd, "resumed.tmp", 0);
        int fd = openat(dfd, "resumed.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
        int len = snprintf(line, sizeof(line), "%s\n", tok);
        int ok = fd >= 0 && write(fd, line, len) == len;
        if (fd >= 0 && close(fd) != 0) ok = 0;
        if (!ok || renameat(dfd, "resumed.tmp", dfd, "resumed") != 0) {
            snprintf(why, sizeof(why), "cannot report resumed in %s: %s", fabric_dir, strerror(errno));
            unlinkat(dfd, "resumed.tmp", 0);
        }
    }
    if (!why[0]) {
        printf("sync-open: resumed with launches held (%s); waiting up to %u ms for every node\n", tok, sync_open_ms);
        double t0 = now_ms();
        while (!got) {
            /* Non-blocking, and a regular file only: the workload could
             * put a FIFO there, whose open or read would block past the
             * deadline. Anything else is no verdict yet. */
            int fd = openat(dfd, "o", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC);
            struct stat st;
            if (fd >= 0 && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))) close(fd), fd = -1;
            if (fd >= 0) {
                ssize_t r = read(fd, line, sizeof(line) - 1);
                close(fd);
                line[r > 0 ? r : 0] = 0;
                if (sscanf(line, "%31s %15s", t, v) == 2 && !strcmp(t, tok))
                    got = !strcmp(v, "open") ? 1 : !strcmp(v, "abort") ? -1 : 0;
            }
            if (got) break;
            if (now_ms() - t0 >= sync_open_ms) {
                snprintf(why, sizeof(why), "no verdict in %s/o after %u ms", fabric_dir, sync_open_ms);
                break;
            }
            usleep(100000);
        }
        if (got < 0) snprintf(why, sizeof(why), "the driver answered abort (a node did not resume, or not in time)");
    }
    if (dfd >= 0) close(dfd);
    int r = open_all(pids, n);
    if (got > 0 && held_fallback)
        snprintf(why, sizeof(why), "%d process(es) without \"resume hold lease\" (or its lease) opened at their resume",
                 held_fallback);
    if (got > 0 && !held_fallback) {
        /* A failed open is reported by the caller. */
        if (r == 0) printf("sync-open: every node resumed: launches let through\n");
    } else printf("sync-open: %s; " SYNC_OPEN_UNSYNCED "\n", why), res_unsynced = 1;
    return r;
}

/* ── Memory guard ─────────────────────────────────────────────────────── */

#ifndef GPUSHARE_CGROUP_ROOT
#define GPUSHARE_CGROUP_ROOT "/sys/fs/cgroup"  /* the host tests build with another */
#endif
#define GUARD_MARGIN (2LL << 30)

/* A cgroup v2 file of pid's cgroup as a number (key: that line of a flat
 * keyed file, as memory.stat; "a+b": the sum of those lines, from one read
 * so they describe one moment): -1 for "max", -2 if it cannot be read. Run
 * without a cgroup namespace of its own, the tool sees the host's path for
 * pid; the container's mount shows the container's cgroup at its root. */
static long long cg_read(int pid, const char *file, const char *key)
{
    char p[1100], line[512], cg[512] = "";
    snprintf(p, sizeof(p), "/proc/%d/cgroup", pid);
    FILE *f = fopen(p, "r");
    while (f && fgets(line, sizeof(line), f))
        if (!strncmp(line, "0::", 3)) snprintf(cg, sizeof(cg), "%s", line + 3), cg[strcspn(cg, "\n")] = 0;
    if (f) fclose(f);
    snprintf(p, sizeof(p), GPUSHARE_CGROUP_ROOT "%s/%s", cg, file);
    if (!(f = fopen(p, "r"))) {
        snprintf(p, sizeof(p), GPUSHARE_CGROUP_ROOT "/%s", file);
        if (!(f = fopen(p, "r"))) return -2;
    }
    long long v = -2;
    if (!key) {
        if (fgets(line, sizeof(line), f)) v = !strncmp(line, "max", 3) ? -1 : strtoll(line, NULL, 10);
        fclose(f);
        return v;
    }
    int want = 1, got = 0;
    for (const char *k = key; (k = strchr(k, '+')); k++) want++;
    v = 0;
    while (got < want && fgets(line, sizeof(line), f)) {
        size_t kl = strcspn(line, " ");
        for (const char *k = key; *k; k += strcspn(k, "+"), k += *k == '+')
            if (kl == strcspn(k, "+") && !strncmp(line, k, kl)) { v += strtoll(line + kl + 1, NULL, 10); got++; }
    }
    fclose(f);
    return got == want ? v : -2;
}

/* How many GPU members the --fabric-map session has, from DIR/members
 * (written by whoever drives it); -1 if it does not say. The directory is
 * the workload's: read without following a link. */
static int fabric_members(void)
{
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC), fd, n = -1;
    char b[16] = "";
    if (dfd < 0) return -1;
    if ((fd = openat(dfd, "members", O_RDONLY | O_NOFOLLOW | O_CLOEXEC)) >= 0) {
        ssize_t got = read(fd, b, sizeof(b) - 1);
        char *e;
        long v = got > 0 ? strtol(b, &e, 10) : -1;
        if (got > 0 && e != b && v > 0 && v < 100000) n = (int)v;
        close(fd);
    }
    close(dfd);
    return n;
}

/* Bytes of GPU memory the pids hold, from NVML; -1 (with why) if unknown. */
static long long gpu_held(const int *pids, int n, char *why, size_t wl)
{
    void *h = dlopen("libnvidia-ml.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!h) { snprintf(why, wl, "cannot load libnvidia-ml.so.1"); return -1; }
    __typeof__(nvmlInit_v2) *init = dlsym(h, "nvmlInit_v2");
    __typeof__(nvmlShutdown) *fini = dlsym(h, "nvmlShutdown");
    __typeof__(nvmlDeviceGetCount_v2) *count = dlsym(h, "nvmlDeviceGetCount_v2");
    __typeof__(nvmlDeviceGetHandleByIndex_v2) *dev = dlsym(h, "nvmlDeviceGetHandleByIndex_v2");
    __typeof__(nvmlDeviceGetComputeRunningProcesses_v3) *procs = dlsym(h, "nvmlDeviceGetComputeRunningProcesses_v3");
    long long sum = -1;
    unsigned nd = 0;
    int matched = 0;
    if (!init || !fini || !count || !dev || !procs) snprintf(why, wl, "libnvidia-ml.so.1 lacks an entry point");
    else if (init() != NVML_SUCCESS) snprintf(why, wl, "nvmlInit failed");
    else {
        if (count(&nd) != NVML_SUCCESS) snprintf(why, wl, "nvmlDeviceGetCount failed");
        else sum = 0;
        for (unsigned d = 0; sum >= 0 && d < nd; d++) {
            nvmlDevice_t dh;
            nvmlProcessInfo_t info[256];
            unsigned np = 256;
            if (dev(d, &dh) != NVML_SUCCESS || procs(dh, &np, info) != NVML_SUCCESS) {
                snprintf(why, wl, "cannot list the processes on GPU %u", d);
                sum = -1;
            }
            for (unsigned k = 0; sum >= 0 && k < np; k++)
                for (int i = 0; i < n; i++) {
                    if ((int)info[k].pid != pids[i]) continue;
                    if (info[k].usedGpuMemory == (unsigned long long)NVML_VALUE_NOT_AVAILABLE) {
                        snprintf(why, wl, "NVML does not report pid %d's GPU memory", pids[i]);
                        sum = -1;
                    } else sum += info[k].usedGpuMemory, matched = 1;
                }
        }
        fini();
    }
    dlclose(h);
    /* A pid without a context has no record, but NVML listing none of them
     * means it reports pids from another pid namespace: their memory is
     * unknown, not 0. */
    if (sum >= 0 && !matched) snprintf(why, wl, "NVML lists none of the pids (another pid namespace?)"), sum = -1;
    return sum;
}

/* After "release", once the pids are locked: the driver checkpoint copies
 * the GPU memory the pids still hold into their host memory. Refuse (-1)
 * if that would not fit in the container's memory limit, less
 * GUARD_MARGIN: the copy would get the container OOM-killed. The headroom counts the page cache the kernel
 * reclaims before it OOM-kills, or a container near its limit with cache
 * (the store's writes, model files) is refused for nothing: the file LRU
 * pages, memory.stat active_file + inactive_file. tmpfs pages sit on the
 * anon LRUs and mlocked ones on the unevictable LRU, so neither is in it
 * (file less shmem less unevictable takes locked /dev/shm pages off twice).
 * Without NVML or a cgroup v2 limit it cannot tell, says so and lets the
 * suspend go on (0).
 *
 * It refuses in a --fabric-map session too; holder decides how far to roll
 * back (without --memory-vote, only a session of one member, DIR/members,
 * rolls back: other nodes were not asked and go on). The pids are one
 * container's. */
/* The container's host memory headroom for pid: limit less usage plus
 * the page cache the kernel reclaims first (see memory_guard). 0 with
 * *room and *cache set, 1 if there is no limit, -1 if none is readable. */
static int host_room(int pid, long long *room, long long *cache)
{
    /* No read sees cache and usage at one moment: cache, usage, cache,
     * usage. The cache counts only from a sample where both cache reads
     * and both usage reads agree: reclaimed and refilled between the
     * reads, it could be credited while usage no longer shows it
     * reclaimable. A few tries; with no agreeing sample no cache is room
     * and the larger usage counts. The headroom errs low, never high. */
    long long max = cg_read(pid, "memory.max", NULL), lru = -1, cur = -1, lru2 = -1, cur2 = -1;
    for (int t = 0; t < 8; t++) {
        lru = cg_read(pid, "memory.stat", "active_file+inactive_file");
        cur = cg_read(pid, "memory.current", NULL);
        lru2 = cg_read(pid, "memory.stat", "active_file+inactive_file");
        cur2 = cg_read(pid, "memory.current", NULL);
        if (lru == lru2 && cur == cur2) break;
    }
    if (max == -1) return 1;
    if (max < 0 || cur < 0) return -1;
    *cache = lru >= 0 && lru == lru2 && cur == cur2 ? lru : 0;
    if (cur2 > cur) cur = cur2;
    *room = max - cur + *cache;
    return 0;
}

/* Before any process releases, while the vote can still stop every node
 * at no cost: what the checkpoint will put into host memory is the GPU
 * memory the pids hold (NVML) less what "release" saves ("plan") to the
 * store. Without --store, release keeps what it saves in host memory too
 * (valloc_save, xdrop_save_all), so all of it counts, and so do the host
 * allocations it saves (plan's second number), which NVML does not count.
 * Refuse (-1) if it would not fit the container's headroom less
 * GUARD_MARGIN; in a --fabric-map session too, as nothing is released yet.
 * Without NVML, a limit, or a library that answers "plan" (an older one),
 * it says so and leaves the decision to memory_guard (0). A process too busy
 * to answer gives -2: the caller treats the attempt as a busy quiesce. The DeepSeek
 * capture this guards against: ~165 GB left per prefill container against
 * ~74 GB of headroom; the copy got every container OOM-killed and no
 * rollback could follow. */
static int plan_guard(const int *pids, int n)
{
    char why[128] = "", rep[GPUSHARE_REPLY_MAX];
    long long held = gpu_held(pids, n, why, sizeof(why)), saves = 0, hsaves = 0, room = 0, cache = 0;
    /* Without NVML's figure every pid is still asked: a busy one means no
     * release on this quiesce. */
    int unknown = held < 0;  /* every pid is asked: a busy one after an unknown answer still gives -2 */
    for (int i = 0; i < n; i++) {
        int r = ctl_rep(pids[i], "plan", rep, sizeof(rep), 1);
        unsigned long long b = 0, hb = 0;
        if (r == 1) continue;  /* shares no GPU memory: releases nothing */
        /* Busy (its state lock): no plan, and no release without one. */
        if (r == -2) { printf("memory plan: pid %d is busy; quiescing again\n", pids[i]); return -2; }
        if (r == -3) { printf("memory plan: pid %d's library predates \"plan\"; checked after release\n", pids[i]); unknown = 1; continue; }
        /* hb: host allocations release copies (absent from an older library: 0). */
        if (r < 0 || sscanf(rep, "ok plan %llu %llu", &b, &hb) < 1) {
            printf("memory plan: pid %d: %s; checked after release\n", pids[i], rep);
            unknown = 1;
            continue;
        }
        saves += (long long)b;
        hsaves += (long long)hb;
    }
    if (held < 0) { printf("memory plan: %s; checked after release\n", why); return 0; }
    if (unknown) return 0;
    /* Without --store, release copies the host allocations it saves into
     * host memory before it frees them, as it does GPU memory: count both. */
    long long need = !store_dir ? held + hsaves : held > saves ? held - saves : 0;
    if (!store_dir && hsaves)
        printf("memory plan: release copies %lld MiB of host allocations into host memory (no --store)\n", hsaves >> 20);
    const char *saved = store_dir ? "saved to the store by release" : "kept in host memory by release (no --store)";
    int h = host_room(pids[0], &room, &cache);
    if (h == 1) { printf("memory plan: checkpoint will copy %lld MiB into host memory; no memory limit\n", need >> 20); return 0; }
    if (h < 0) { printf("memory plan: no cgroup v2 memory limit readable for pid %d; checked after release\n", pids[0]); return 0; }
    if (need + GUARD_MARGIN <= room) {
        printf("memory plan: checkpoint will copy %lld MiB into host memory (%lld MiB held, %lld MiB %s); "
               "%lld MiB headroom\n", need >> 20, held >> 20, saves >> 20, saved, room >> 20);
        return 0;
    }
    printf("refused: the checkpoint would copy %lld MiB of GPU memory into host memory, over the container's "
           "%lld MiB headroom (less a %lld MiB margin): %lld MiB held, %lld MiB %s; nothing released\n",
           need >> 20, room >> 20, GUARD_MARGIN >> 20, held >> 20, saves >> 20, saved);
    return -1;
}

/* What the guard measured: need is the bytes the driver checkpoint would
 * copy, room the container's headroom (0 when usage is at or over the
 * limit, which cgroup v2 allows for a while), unlimited set when there is
 * no limit; known 0 (with why) when either cannot be told. */
struct guard { long long need, room, cache; int known, unlimited; char why[128]; };

static void memory_measure(const int *pids, int n, struct guard *g)
{
    memset(g, 0, sizeof(*g));
    g->need = gpu_held(pids, n, g->why, sizeof(g->why));
    if (g->need < 0) return;
    int h = host_room(pids[0], &g->room, &g->cache);
    if (h == 1) { g->unlimited = g->known = 1; return; }
    if (h < 0) { snprintf(g->why, sizeof(g->why), "no cgroup v2 memory limit readable for pid %d", pids[0]); return; }
    if (g->room < 0) g->room = 0;
    g->known = 1;
}

/* 1 if the measured copy does not fit, with the margin. */
static int guard_over(const struct guard *g)
{
    return g->known && !g->unlimited && g->need + GUARD_MARGIN > g->room;
}

static void refused_line(const struct guard *g)
{
    printf("refused: the checkpoint would copy %lld MiB of GPU memory into host memory, over the container's "
           "%lld MiB headroom (less a %lld MiB margin)\n", g->need >> 20, g->room >> 20, GUARD_MARGIN >> 20);
}

static int memory_guard(const int *pids, int n)
{
    struct guard g;
    memory_measure(pids, n, &g);
    long long need = g.need, room = g.room, cache = g.cache;
    if (!g.known) { printf("memory guard: %s; not checked\n", g.why); return 0; }
    if (g.unlimited) { printf("memory guard: checkpoint copies %lld MiB into host memory; no memory limit\n", need >> 20); return 0; }
    if (!guard_over(&g)) {
        printf("memory guard: checkpoint copies %lld MiB into host memory; %lld MiB headroom (%lld MiB of it page cache)\n",
               need >> 20, room >> 20, cache >> 20);
        return 0;
    }
    refused_line(&g);
    return -1;
}

/* --memory-vote: the guard across the nodes of a --fabric-map session.
 * Every node has released and locked by now, so a refusal must stop all
 * of them:
 * each writes its measured figures to DIR/m, "<attempt> fit|refuse|unknown
 * <need MiB> <headroom MiB>" (headroom -1: no limit; unknown: NVML or the
 * limit cannot be read), and waits for DIR/md, written by whoever drives
 * the nodes once every node has: "<attempt> go" if none refused, else
 * "<attempt> abort". attempt is the quiesce attempt that got "go". The
 * driver sends one verdict per attempt to every node and never changes it.
 *
 * The driver counts only a vote it has claimed: it renames DIR/m to
 * DIR/mc (on the node's filesystem, an atomic step) and reads DIR/mc. A
 * node that voted "fit" or "unknown" and has no verdict by deadline tries
 * to take its vote back by removing DIR/m. One of the two wins:
 *   - the removal succeeds: the driver never read this vote, so it cannot
 *     send "go" to any node for this attempt. The node writes "refuse" to
 *     DIR/m (so that the driver aborts the others at once) and rolls back.
 *   - the removal fails (the driver claimed the vote, or DIR/m cannot be
 *     removed): the vote may count toward a "go". The node waits another
 *     memory_vote_ms for the verdict and follows it. With none, it neither
 *     rolls back nor goes on, since another node may have been told "go":
 *     it stays released with its launches held (MVOTE_UNDECIDED), and the
 *     agent replaces the group.
 * A node that voted "refuse" gives up at deadline: no driver sends "go" over
 * a "refuse". So a node rolls back only on "abort" or when no node can be
 * told "go", and a node told "go" checkpoints: no two nodes of an attempt
 * act on different outcomes. Returns 1 for go, 0 for abort, -1 with no
 * verdict and no "go" possible (roll back), MVOTE_UNDECIDED with no verdict
 * and a "go" possible. */
#define MVOTE_UNDECIDED (-2)
static int write_mvote(int dfd, const char *line)
{
    unlinkat(dfd, "m.tmp", 0);
    int fd = openat(dfd, "m.tmp", O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0644);
    int len = (int)strlen(line), ok = fd >= 0 && write(fd, line, len) == len;
    if (fd >= 0 && close(fd) != 0) ok = 0;
    if (!ok || renameat(dfd, "m.tmp", dfd, "m") != 0) {
        fprintf(stderr, "%s/m: %s\n", fabric_dir, strerror(errno));
        unlinkat(dfd, "m.tmp", 0);
        return -1;
    }
    return 0;
}

/* How memory_vote ended without a verdict, for holder's "refused:" line. */
static const char *mvote_why = "";

static int memory_vote(const int *pids, int n, int attempt, double deadline, struct guard *g)
{
    char line[160], v[16];
    memory_measure(pids, n, g);
    const char *mine = !g->known ? "unknown" : guard_over(g) ? "refuse" : "fit";
    if (!g->known) printf("memory guard: %s; voting unknown\n", g->why);
    else if (g->unlimited) printf("memory guard: checkpoint copies %lld MiB into host memory; no memory limit; voting fit\n", g->need >> 20);
    else printf("memory guard: checkpoint copies %lld MiB into host memory; %lld MiB headroom (%lld MiB of it page cache); "
                "voting %s\n", g->need >> 20, g->room >> 20, g->cache >> 20, mine);
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    if (dfd < 0) { fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno)); mvote_why = "no vote written"; return -1; }
    snprintf(line, sizeof(line), "%d %s %lld %lld\n", attempt, mine, g->need < 0 ? -1 : g->need >> 20,
             !g->known ? -2 : g->unlimited ? -1 : g->room >> 20);
    int r = -2, counted = 0;
    if (write_mvote(dfd, line) < 0) r = -1, mvote_why = "no vote written";  /* no vote: nothing to count */
    while (r == -2) {
        /* A regular file only, read without blocking: the directory is the
         * workload's, which could put a FIFO there. */
        int fd = openat(dfd, "md", O_RDONLY | O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC), a = -1;
        struct stat st;
        if (fd >= 0 && (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))) close(fd), fd = -1;
        if (fd >= 0) {
            ssize_t got = read(fd, line, sizeof(line) - 1);
            close(fd);
            line[got > 0 ? got : 0] = 0;
            if (sscanf(line, "%d %15s", &a, v) == 2 && a == attempt && (!strcmp(v, "go") || !strcmp(v, "abort"))) {
                r = !strcmp(v, "go");
                if (r && counted)
                    printf("memory vote: \"go\" for attempt %d came after the deadline: going on\n", attempt);
                break;
            }
        }
        if (now_ms() >= deadline) {
            if (counted) {
                fprintf(stderr, "no verdict in %s/md for attempt %d, and this node's vote may count toward a \"go\"\n",
                        fabric_dir, attempt);
                r = MVOTE_UNDECIDED;
                break;
            }
            if (!strcmp(mine, "refuse")) {
                fprintf(stderr, "no verdict in %s/md for attempt %d by the deadline\n", fabric_dir, attempt);
                mvote_why = "this node voted refuse, so no node can be told \"go\"";
                r = -1;
                break;
            }
            /* Take the vote back before the driver claims it (DIR/mc). */
            if (unlinkat(dfd, "m", 0) == 0) {
                snprintf(line, sizeof(line), "%d refuse %lld %lld\n", attempt, g->need < 0 ? -1 : g->need >> 20,
                         !g->known ? -2 : g->unlimited ? -1 : g->room >> 20);
                if (write_mvote(dfd, line) < 0)
                    fprintf(stderr, "%s/m: cannot write \"refuse\" (above); the other nodes give up at their own "
                            "deadline\n", fabric_dir);
                printf("memory vote: no verdict for attempt %d by the deadline: vote taken back before the driver "
                       "read it\n", attempt);
                mvote_why = "this node took its vote back before the driver read it, so no node can be told \"go\"";
                r = -1;
                break;
            }
            int e = errno;
            if (e == ENOENT)
                printf("memory vote: no verdict for attempt %d by the deadline, and the driver has read this node's "
                       "vote: waiting up to %u ms for its verdict\n", attempt, memory_vote_ms);
            else
                printf("memory vote: no verdict for attempt %d by the deadline, and the vote cannot be taken back "
                       "(%s/m: %s): waiting up to %u ms for the driver's verdict\n", attempt, fabric_dir, strerror(e),
                       memory_vote_ms);
            counted = 1;
            deadline = now_ms() + memory_vote_ms;
        }
        usleep(100000);
    }
    close(dfd);
    return r;
}

/* After a memory vote's "abort": every node rolls back. Their resumes
 * re-bind multicast memory across the nodes, so this node's launches stay
 * held until every node has resumed (sync-open, DIR/resumed and DIR/o),
 * or memory_vote_ms. Every node writes its handle list (DIR/out) and its
 * resumed marker, even one that released nothing (no process with a
 * control socket: an empty list), as its resume after a checkpoint does:
 * the driver merges every node's list before any node gets DIR/in, and
 * opens only once every node has resumed, so a node that skipped them
 * would leave its peers' rollback waiting with their launches held. Such
 * a node's workload runs whatever the exchange does: its failure is the
 * peers' (they wait for the list, bounded), not a rollback failure here.
 * what names the failure ("suspend refused", "suspend failed"). Returns 0
 * if the workload runs as before. A failure prints the line the agent
 * reads as a source left suspended (gpushare.go, suspendRollbackFailed). */
static int memory_rollback(const int *pids, int n, int shared, int locked, const char *what)
{
    sync_gate = 1;
    sync_open_ms = memory_vote_ms;
    int stuck = locked && rollback(pids, n);  /* a process left locked cannot run */
    int r = remap_all(pids, n);  /* even so: the other nodes wait for this node's list */
    if (r >= 0) r = open_synced(pids, n);
    int bad = stuck || (shared && r < 0);
    if (r < 0 && !bad)
        fprintf(stderr, "no process here released GPU memory, so the workload runs; the handle exchange or "
                "sync-open with the other nodes failed (above)\n");
    if (bad) fprintf(stderr, "%s; suspend failed and so did the rollback: the "
                     "workload may be stuck (errors above)\n", what);
    else fprintf(stderr, "%s; rolled back, the workload runs as before\n", what);
    return bad ? -1 : 0;
}

/* A node that cannot take part in the memory vote (its "release" or its
 * lock failed)
 * votes "refuse" for attempt, with unknown figures, so that the driver
 * aborts the others at once instead of leaving them to their deadline.
 * Returns -1 if the vote cannot be written: the others then give up at
 * their own deadline. */
static int mvote_refuse(int attempt)
{
    char line[64];
    int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
    snprintf(line, sizeof(line), "%d refuse -1 -2\n", attempt);
    int r = dfd < 0 ? -1 : write_mvote(dfd, line);
    if (dfd < 0) fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno));
    if (dfd >= 0) close(dfd);
    if (r < 0) fprintf(stderr, "cannot vote \"refuse\" (above); the other nodes give up at their own deadline\n");
    return r;
}

/* Every pid's marker (marker_get): 0, or -1 (printed) if one was not
 * written whole, or if an identity in it cannot be verified: this
 * holder's start time, or a pid's (id_start, read around its preflight
 * state check) that cannot be read now or differs (pid_is_target: the
 * pid is lost). A marker with an unknown start time could not tell its
 * process from a later one with the same pid number: none is written
 * with one. */
static int publish_markers(const int *pids, int n)
{
    char path[256], buf[96];
    unsigned long long me = 0;
    if (pid_start(getpid(), &me) < 0 || !me) {
        fprintf(stderr, "the holder's own start time cannot be verified (/proc/%d/stat): no marker, rolling back\n",
                (int)getpid());
        return -1;
    }
    for (int i = 0; i < n; i++) {
        state_path(path, sizeof(path), pids[i], "holder");
        TOOL_HOOK("marker", pids[i]);
        int k = id_index(pids[i]);
        if (k < 0 || !id_start[k] || !pid_is_target(pids[i])) {
            fprintf(stderr, "pid=%d: no marker, rolling back\n", pids[i]);
            return -1;
        }
        snprintf(buf, sizeof(buf), "%d %llu %llu %d\n", (int)getpid(), me, id_start[k], n);
        if (write_file(path, buf) < 0) {
            fprintf(stderr, "pid=%d: cannot publish the holder marker " STATE_DIR "/%s: %s: rolling back\n", pids[i],
                    path, strerror(errno));
            return -1;
        }
    }
    return 0;
}

/* A request's reply (signal_holder): STATE_DIR/req-<id>.reply, named by
 * the request's id alone, so that no other request reads or removes it
 * (whatever pid it names first). */
static void reply_name(char *buf, size_t len, uintptr_t rid)
{
    snprintf(buf, len, "req-%016llx.reply", (unsigned long long)rid);
}

/* A reply the holder published after its caller gave up (the caller
 * removes only what it read, or a reply not there yet) is never read:
 * each request removes the replies, and reply temp files, older than
 * REPLY_MAX_AGE_S. A caller waits at most 600 s (resume; stop 60 s) after
 * its signal, and the holder writes the reply after that signal, so a
 * reply older than an hour has no caller waiting, whichever request or
 * pid it answers. Wall-clock times (file mtimes): a clock stepped forward
 * by more than the margin could remove a reply still awaited; its caller
 * then times out (failed/unknown), as with no reply. */
#define REPLY_MAX_AGE_S 3600

static void expire_replies(void)
{
    int d = state_dir(), dd = d < 0 ? -1 : dup(d);
    DIR *dir = dd < 0 ? NULL : fdopendir(dd);
    if (!dir) {
        if (dd >= 0) close(dd);
        return;
    }
    rewinddir(dir);  /* the dup shares the offset of every earlier listing */
    time_t now = time(NULL);
    struct dirent *e;
    while ((e = readdir(dir)) != NULL) {
        const char *nm = e->d_name;  /* req-<16 hex digits>.reply[.tmp] */
        struct stat st;
        if (strncmp(nm, "req-", 4) != 0 || strspn(nm + 4, "0123456789abcdef") != 16 ||
            (strcmp(nm + 20, ".reply") != 0 && strcmp(nm + 20, ".reply.tmp") != 0))
            continue;
        if (fstatat(d, nm, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode) ||
            now - st.st_mtime <= REPLY_MAX_AGE_S)
            continue;
        if (unlinkat(d, nm, 0) == 0)
            fprintf(stderr, "removed %s/%s: a reply no caller waits for (older than %d s)\n", STATE_DIR, nm,
                    REPLY_MAX_AGE_S);
    }
    closedir(dir);
}

/* "<word> <op> <id>", published whole (rename): the caller of request rid
 * reads it and removes it. No id (a plain kill): no caller to answer. */
static void publish_reply(uintptr_t rid, const char *op, const char *word, int pid0)
{
    char name[64], tmp[72], line[96];
    (void)pid0;  /* the test hook's */
    if (!rid) return;
    reply_name(name, sizeof(name), rid);
    snprintf(tmp, sizeof(tmp), "%s.tmp", name);
    snprintf(line, sizeof(line), "%s %s %016llx\n", word, op, (unsigned long long)rid);
    TOOL_HOOK("publish", pid0);
    int d = state_dir();
    if (d < 0 || write_file(tmp, line) < 0 || renameat(d, tmp, d, name) != 0) {
        fprintf(stderr, "cannot publish the reply to request %016llx (%s): %s; its caller times out\n",
                (unsigned long long)rid, op, strerror(errno));
        if (d >= 0) unlinkat(d, tmp, 0);
    }
}

static int holder(const int *pids, int n, unsigned timeout_ms, int report_fd)
{
    struct frozen *fz = calloc(n, sizeof(*fz));
    char path[256];
    int ok = 0;
    sigset_t ctl_set;  /* resume (SIGUSR1/SIGTERM/SIGINT) and stop (SIGUSR2) */
    sigemptyset(&ctl_set);
    sigaddset(&ctl_set, SIGUSR1);
    sigaddset(&ctl_set, SIGUSR2);
    sigaddset(&ctl_set, SIGTERM);
    sigaddset(&ctl_set, SIGINT);

    /* Not "resumed": without the API the pids' CUDA state cannot be read,
     * and a pid can be CHECKPOINTED with no marker (after full-save) or
     * stopped (after stop). */
    if (load_api(pids, n) < 0) { set_result("refused", "unknown", "cuda"); goto out; }
    /* Each pid must run, before anything is asked of it: one CUDA
     * CHECKPOINTED with no marker (after full-save), LOCKED, or stopped
     * (after stop) is not suspended again, and no failure below could say
     * "resumed" for it. */
    for (int i = 0; i < n; i++) {
        CUprocessState s = CU_PROCESS_STATE_RUNNING;
        /* Its identity (start time) before and after the state read: the
         * same process both times, or the state read may be another's
         * (its pid number reused between them). Recorded for the marker
         * and every later action on it (pid_is_target). */
        unsigned long long st0 = 0, st1 = 0;
        int k = id_index(pids[i]), s0 = pid_start(pids[i], &st0);
        int r = get_state(pids[i], &s), fr = pid_frozen(pids[i]);
        TOOL_HOOK("preflight", pids[i]);
        int s1 = pid_start(pids[i], &st1);
        if (k < 0 || s0 < 0 || s1 < 0 || !st0) {
            fprintf(stderr, "pid=%d: its start time cannot be read: not suspended\n", pids[i]);
            set_result("refused", "unknown", "state");
            goto out;
        }
        if (st1 != st0) {
            fprintf(stderr, "pid=%d: its start time changed while its state was read (another process has its "
                    "number): not suspended\n", pids[i]);
            set_result("refused", "unknown", "state");
            goto out;
        }
        id_start[k] = st0;
        if (r == -1 || (r == 0 && s == CU_PROCESS_STATE_FAILED) || fr < 0) {
            fprintf(stderr, "pid=%d: its state cannot be read (CUDA %s): not suspended\n", pids[i],
                    r == 0 ? state_name(s) : "unknown");
            set_result("refused", "unknown", fr < 0 && r == 0 && s != CU_PROCESS_STATE_FAILED ? "state" : "cuda");
            goto out;
        }
        if (r == -2 || fr || s != CU_PROCESS_STATE_RUNNING) {
            fprintf(stderr, "pid=%d does not run (CUDA %s%s): not suspended again\n", pids[i],
                    r == 0 ? state_name(s) : "unknown", r == -2 || fr ? ", stopped" : "");
            set_result("refused", r == 0 && !fr && s == CU_PROCESS_STATE_LOCKED ? "locked" : "suspended",
                       "already-suspended");
            goto out;
        }
    }
    /* Each SIGSTOP (stop) goes only through a pidfd of the process
     * recorded: without one the pid could only be stopped by number.
     * Opened once every pid's state was read: nothing has been asked of
     * any pid yet, and each runs. */
    for (int i = 0; i < n; i++)
        if (id_pidfd_open(pids[i]) < 0) {
            fprintf(stderr, "pid=%d: no pidfd for it: not suspended\n", pids[i]);
            int lost = !pid_is_target(pids[i]);
            set_result("refused", lost ? "unknown" : "resumed", lost ? "state" : "internal");
            goto out;
        }
    /* A quiesce that fails resumes every pid (resume_all); a pid whose
     * resume failed (unresumed, from the last resume_all) stays held. */
    int unresumed = 0;

    /* Processes that share GPU memory drop their shared mappings first:
     * CUDA calls block once locked. "hold" holds the app's launches in
     * libnvsnap_gpushare's gate (until "resume"), catch_up lets the ranks
     * behind catch up, and "quiesce" checks every process can release; only
     * then does any process "release". Busy: GPU work waits on work not
     * launched yet (e.g. a peer's NCCL kernel on another node). With other
     * nodes, the ranks stay held and catch up over the next attempts. A
     * library without "hold" quiesces one process at a time: busy reopens
     * and retries. */
    int shared = 0;
    if (fabric_dir) {  /* a previous suspend's votes, relative to DIR: a path of any length */
        static const char *const stale[] = { "q", "d", "m", "md", "mc" };
        int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
        if (dfd < 0) { fprintf(stderr, "%s: %s\n", fabric_dir, strerror(errno)); goto out; }
        for (size_t i = 0; i < sizeof(stale) / sizeof(stale[0]); i++) {
            /* A memory vote or verdict left over would be read as this
             * suspend's (attempts start at 0 again): no vote without
             * removing it. */
            if (unlinkat(dfd, stale[i], 0) != 0 && errno != ENOENT && memory_vote_ms && stale[i][0] == 'm') {
                fprintf(stderr, "%s/%s: %s: a previous memory vote file cannot be removed\n", fabric_dir, stale[i],
                        strerror(errno));
                close(dfd);
                goto out;
            }
        }
        close(dfd);
    }
    /* The deadline is wall-clock time: an attempt takes far longer than its
     * 250 ms pause (a busy pid waits up to 2 s to drain, a catch-up up to
     * 10 s, and a node's vote waits for every other node's), so counting
     * attempts let a 120 s timeout run for 27 minutes. With --fabric-map the
     * driver ends the session at the deadline with an "abort" verdict, the
     * same attempt on every node; this node's own deadline, a minute later,
     * only covers a driver that never answers. */
    /* --timeout-ms 0 waits forever, on one node only: main refuses it with
     * --fabric-map. */
    double deadline = timeout_ms ? now_ms() + timeout_ms + (fabric_dir ? 60000 : 0) : 1e300;
    int catchup = 1, holding = 0, nudge = 0, vote_attempt = 0;
    for (int tries = 0;; tries++) {
        int r = -3;
        if (catchup) {
            if (!holding && fabric_dir) wait_slot();
            r = ctl_all_par(pids, n, "hold");  /* after a quiesce: launches only */
            if (r == -3) catchup = 0;  /* nothing held */
            else if (r >= 0) holding = 1, r = catch_up(pids, n, nudge);
        }
        if (!catchup) r = ctl_all(pids, n, "quiesce");
        nudge = 0;
        if (r < 0 && r != -2) { unresumed = resume_all(pids, n); goto quiesce_failed; }
        /* Each time quiesced, before voting "ok": every process's
         * allocations are known and none is released. Every quiesce, not
         * the first only: between attempts the processes run (or keep
         * running host code while held) and may allocate more. A refusal
         * votes "busy", so no "go" counts this node, then gives up: the
         * driver aborts the other nodes (a member that fails ends the
         * session). */
        /* The "void" probe first: a library that could not void after a
         * release refuses before the guard measures or this node votes. */
        int vp = r > 0 ? void_probe(pids, n) : 0;
        int plan = vp < 0 ? vp : r >= 0 ? plan_guard(pids, n) : 0;
        if (plan == -2) r = -2;  /* as a busy quiesce: resumed or held, voted "busy", tried again */
        if (plan == -1) {
            if (fabric_dir) {
                int dfd = open(fabric_dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
                if (dfd >= 0) {
                    write_vote(dfd, tries, 0);
                    close(dfd);
                }
            }
            /* Refused before anything was released: resumed, or not. */
            unresumed = resume_all(pids, n);
            if (unresumed) set_result("failed", "unknown", "memory");
            else set_result("refused", "resumed", "memory");
            goto out;
        }
        /* Busy with no other node to wait for (or an older library): start over. */
        if (r == -2 && (!holding || !fabric_dir)) unresumed = resume_all(pids, n), holding = 0;
        if (fabric_dir) {  /* every node must be quiesced before any releases */
            int v = node_vote(tries, r >= 0, deadline);
            if (v < 0) { unresumed = resume_all(pids, n); goto quiesce_failed; }
            if (v == 1) { shared = r > 0; vote_attempt = tries; break; }
            if (holding && (tries + 1) % HOLD_ROUNDS) nudge = r >= 0;  /* keep holding: catch up */
            else {
                if (r >= 0 || holding) unresumed = resume_all(pids, n);
                holding = 0;
            }
        } else if (r >= 0) {
            shared = r > 0;
            break;
        }
        if (now_ms() >= deadline) {
            if (holding) unresumed = resume_all(pids, n);
            printf("quiesce: not quiesced after %d attempt(s) in %u ms: rolling back\n", tries + 1,
                   timeout_ms + (fabric_dir ? 60000 : 0));
            goto quiesce_failed;
        }
        if (!holding) usleep(250000);
    }
    char release[600] = "release";
    if (store_dir) snprintf(release, sizeof(release), "release %s %s%s%s", store_dir, ckpt_dir,
                            cache_dir ? " " : "", cache_dir ? cache_dir : "");
    if (shared && ctl_all_par(pids, n, release) < 0) {
        if (memory_vote_ms) {
            /* The other nodes have released and wait for this node's
             * vote: refuse, so that they are aborted, and roll back with
             * them (handle list and resumed marker), as on an abort. */
            printf("release failed (above): voting refuse, so that every node of the session rolls back\n");
            mvote_refuse(vote_attempt);
        }
        /* Every rollback step must succeed for "resumed": a failed "void"
         * leaves the app's fds half voided, not rolled back (unknown). */
        if (void_all(pids, n) < 0) {
            fprintf(stderr, VOID_FAILED);
            set_result("failed", "unknown", "rollback");
        } else if (memory_vote_ms) {
            if (memory_rollback(pids, n, shared, 0, "suspend failed") < 0) set_result("failed", "suspended", "rollback");
            else set_result("failed", "resumed", "release");
        } else undo(pids, n, 0, shared, "failed", "release");
        goto out;
    }
    if (lock_all(pids, n, timeout_ms) < 0) {
        if (memory_vote_ms) {  /* as a failed release: the others wait for this node's vote */
            printf("lock failed (above): voting refuse, so that every node of the session rolls back\n");
            mvote_refuse(vote_attempt);
        }
        if (shared && void_all(pids, n) < 0) {
            fprintf(stderr, VOID_FAILED);
            set_result("failed", "unknown", "rollback");
        } else if (memory_vote_ms) {
            if (memory_rollback(pids, n, shared, 1, "suspend failed") < 0) set_result("failed", "suspended", "rollback");
            else set_result("failed", "resumed", "lock");
        } else undo(pids, n, 1, shared, "failed", "lock");
        goto out;
    }
    /* The memory guard measures only now: locked, the processes make no
     * CUDA call until the unlock, so NVML's figure is what the driver
     * checkpoint copies. Measured before the lock, an allocation through a
     * path the shim does not hold (cuMemAllocPitch, managed memory, arrays,
     * a module load) could land after it, and the plan before release
     * cannot hold those either. */
    if (memory_vote_ms) {
        struct guard g;
        int v = memory_vote(pids, n, vote_attempt, now_ms() + timeout_ms, &g);
        if (v == MVOTE_UNDECIDED) {
            /* Not rolled back: a node told "go" has released for good, and
             * this one's remap would wait on its handles. The processes stay
             * released and locked until the agent replaces the group, which
             * the line below asks for (suspendRollbackFailed). */
            printf("refused: no memory vote verdict, and this node's vote may have counted toward a \"go\" another "
                   "node took: neither checkpointed nor rolled back\n");
            fprintf(stderr, "suspend failed and so did the rollback: not attempted after a memory vote with no "
                    "verdict; the workload stays released and locked (replace it)\n");
            set_result("failed", "suspended", "rollback");
            goto out;
        }
        if (v != 1) {
            if (guard_over(&g)) refused_line(&g);
            else if (v == 0) printf("refused: the memory vote was aborted: another node refused (its checkpoint would not "
                                    "fit in its host memory, or it had no verdict in time)\n");
            else printf("refused: no memory vote verdict by the deadline (%s)\n", mvote_why);
            if (void_before_undo(pids, n, shared) < 0) goto out;
            if (memory_rollback(pids, n, shared, 1, "suspend refused") < 0) set_result("failed", "suspended", "rollback");
            else set_result("refused", "resumed", "memory");
            goto out;
        }
    } else if (memory_guard(pids, n) < 0) {
        if (fabric_dir && shared && fabric_members() != 1) {
            /* No memory vote: the other nodes were not asked and go on to
             * checkpoint, so this node's remap would wait on handles they
             * never send (with nothing released here, undo only unlocks). Neither checkpoint (the copy would get the
             * container OOM-killed) nor roll back: the processes stay
             * released and locked, and the line below asks the agent to
             * replace them (suspendRollbackFailed). */
            fprintf(stderr, "suspend failed and so did the rollback: not attempted in a --fabric-map session of "
                    "other nodes without --memory-vote; the workload stays released and locked (replace it)\n");
            set_result("failed", "suspended", "rollback");
            goto out;
        }
        if (void_before_undo(pids, n, shared) == 0) undo(pids, n, 1, shared, "refused", "memory");
        goto out;
    }
    for (int i = 0; i < n; i++) {
        if (freeze_pid(pids[i], &fz[i], 1) < 0) {
            thaw_all(fz, n);
            if (void_before_undo(pids, n, shared) == 0) undo(pids, n, 1, shared, "failed", "freeze");
            goto out;
        }
    }
    int rdma_left = 0;
    for (int i = 0; shared && i < n; i++) {
        int v = void_pid(pids[i], &fz[i], 0);
        if (v == -2) {
            /* Voided, but RDMA the dump cannot take is left (a verbs file
             * opened after "release", say): the rest are voided too, then
             * the capture rolls back, as after a failed release. */
            printf("pid=%d: RDMA left at \"void\" (above): not checkpointed, rolling back\n", pids[i]);
            rdma_left = 1;
        } else if (v < 0) {
            thaw_all(fz, n);
            fprintf(stderr, VOID_FAILED);
            set_result("failed", "unknown", "rollback");
            goto out;
        }
    }
    if (rdma_left) {
        thaw_all(fz, n);
        undo(pids, n, 1, shared, "failed", "release");
        goto out;
    }
    for (int i = 0; i < n; i++) {
        /* Its references would pin the freed memory in the checkpoint, and
         * CRIU cannot dump the keeper's private fd table. */
        /* "void" joined it, but a joined thread is still listed until it
         * has fully exited (its fd table goes after the join's wake-up):
         * wait for that, at most 2 s. */
        int k = has_keeper(pids[i], &fz[i]);
        for (int t = 0; k && t < 200; t++) usleep(10000), k = has_keeper(pids[i], &fz[i]);
        if (k) {
            printf("pid=%d still has a " GPUSHARE_KEEPER_THREAD " thread after \"void\" (or its threads cannot be "
                   "listed): not checkpointed\n", pids[i]);
            thaw_all(fz, n);
            undo(pids, n, 1, shared, "failed", "freeze");
            goto out;
        }
    }
    if (each_par(pids, n, do_checkpoint)) {
        undo(pids, n, 1, shared, "failed", "checkpoint"); /* restore runs on the (unfrozen) restore thread */
        thaw_all(fz, n);
        goto out;
    }
    /* The markers make this holder findable: the control signals wait for
     * sigwait below from now on (see out). Every pid's marker must be
     * there before success is reported: resume and stop find the holder,
     * and its whole group, only through them. */
    sigprocmask(SIG_BLOCK, &ctl_set, NULL);
    if (publish_markers(pids, n) < 0) {
        /* Rolled back as a failed checkpoint, still under the run locks,
         * then the markers go: "resumed" only if both worked. Only the
         * pids still verified: one that failed its identity check is not
         * the process this suspend changed (pid_is_target), and is left
         * alone; then no one can tell the group rolled back (unknown). */
        int *mine = malloc(n * sizeof(*mine)), nm = 0;
        for (int i = 0; mine && i < n; i++)
            if (pid_is_target(pids[i])) mine[nm++] = pids[i];
        if (mine) undo(mine, nm, 1, shared, "failed", "state");
        free(mine);
        if (!mine || nm < n) {
            fprintf(stderr, "%d pid(s) failed the identity check and were not rolled back: state unknown\n",
                    n - nm);
            set_result("failed", "unknown", "state");
        }
        thaw_all(fz, n);
        int left = 0;
        for (int i = 0; i < n; i++) {
            state_path(path, sizeof(path), pids[i], "holder");
            left += state_unlink(path) != 0;
        }
        if (left && !strcmp(res_source, "resumed")) {
            fprintf(stderr, "rolled back, but %d holder marker(s) could not be removed: state unknown\n", left);
            set_result("failed", "unknown", "state");
        }
        goto out;
    }
    ok = 1;
    goto out;

quiesce_failed:
    if (unresumed) fprintf(stderr, "quiesce failed and %d pid(s) did not resume: their GPU launches stay held\n", unresumed);
    set_result("failed", unresumed ? "unknown" : "resumed", "quiesce");

out:;
    /* The control signals are blocked before anyone can learn this holder
     * exists (its markers, published above): a resume or stop sent before
     * the block would take its default action and kill the holder, losing
     * the freeze while GPU state stays checkpointed. Blocked, they wait for
     * sigwait below. The markers name this holder and the pid by their
     * start times as well (marker_get, signal_holder): pid numbers are
     * reused. */
    /* A target lost (pid_is_target) was not undone: never "resumed". */
    if (!ok && ids_lost() && res_source && !strcmp(res_source, "resumed")) {
        fprintf(stderr, "a pid failed its identity check and was left alone: state unknown\n");
        set_result(res_outcome ? res_outcome : "failed", "unknown", res_class ? res_class : "state");
    }
    /* "1", or "0 <outcome> <source> <class>" for the parent's result line. */
    char report[96];
    int rl = ok ? snprintf(report, sizeof(report), "1")
                : snprintf(report, sizeof(report), "0 %s %s %s", res_outcome ? res_outcome : "failed",
                           res_source ? res_source : "unknown", res_class ? res_class : "error");
    if (write(report_fd, report, rl) != rl) { /* parent gone */ }
    close(report_fd);
    if (!ok) { free(fz); return 1; }

    /* Hold the freeze until resume (SIGUSR1/SIGTERM/SIGINT) or stop (SIGUSR2). */

    uintptr_t rid = 0;
    for (;;) {
        /* The request's id (the signal's value; 0 for a plain kill) names
         * its reply, which also says the operation: a caller takes no
         * other request's reply. */
        siginfo_t si;
        int sig;
        while ((sig = sigwaitinfo(&ctl_set, &si)) < 0 && errno == EINTR) {}
        rid = sig > 0 && si.si_code == SI_QUEUE ? (uintptr_t)si.si_value.sival_ptr : 0;
        if (sig == SIGUSR2) {
            /* SIGSTOP first: the traced threads stop again as soon as they
             * are detached, and the untraced restore thread stops now. A
             * pid that fails its identity check (pid_is_target) is not
             * signalled, and is a failed stop: whatever has its number now
             * was not stopped by this holder. The wait looks at the pid
             * number only: the identity is checked after it (a pid lost
             * earlier stays lost), so a pid lost before or during it fails. */
            /* Through its pidfd (signal_target): a pid number reused
             * after the check never gets the SIGSTOP. One not sent is a
             * failed stop. */
            int ok_stop = 1;
            for (int i = 0; i < n; i++)
                if (signal_target(pids[i], SIGSTOP) < 0) ok_stop = 0;
            thaw_all(fz, n);
            for (int i = 0; i < n; i++) ok_stop &= wait_all_stopped(pids[i]) == 0 && pid_is_target(pids[i]);
            printf("stop: all pids SIGSTOPped, holder exiting (%s)\n", ok_stop ? "ok" : "FAILED");
            /* A marker that stays would make the pids look held, and names
             * this holder, which is gone: the state is not known, never
             * "ok", and no retry can use it. */
            int unlinked = 1;
            TOOL_HOOK("unlink", pids[0]);
            for (int i = 0; i < n; i++) {
                state_path(path, sizeof(path), pids[i], "holder");
                if (state_unlink(path)) unlinked = 0;
            }
            pids_unlock();
            publish_reply(rid, "stop", !unlinked ? "unknown" : ok_stop ? "ok" : "fail", pids[0]);
            TOOL_HOOK("reported", pids[0]);
            free(fz);
            return ok_stop && unlinked ? 0 : 1;
        }
        printf("resume requested (signal %d)\n", sig);
        /* A pid lost while held (pid_is_target: it died, or its number
         * names another process) can never be resumed by this holder, and
         * nothing is done to it: the group is neither resumed nor all
         * suspended. "lost" (the caller's unknown), and the rest stay
         * frozen as they are; so does every later request. Checked for
         * every pid first, then at each step (full_restore, remap_all). */
        for (int i = 0; i < n; i++) pid_is_target(pids[i]);
        if (!ids_lost() && full_restore(pids, n) == 0 && remap_all(pids, n) >= 0) break;
        /* Stay frozen (and locked): a thawed CHECKPOINTED process would crash. */
        /* "replace": the CUDA restore may have run (a UCX load failed
         * after it); no re-run can help. */
        publish_reply(rid, "resume", ids_lost() ? "lost" : __atomic_load_n(&must_replace, __ATOMIC_SEQ_CST) ? "replace" : "fail",
                      pids[0]);
    }
    thaw_all(fz, n);
    printf("thawed all pids\n");
    /* The pids run now. A marker that stays says they are suspended (a
     * later status, stop or resume takes them for held): not "ok". */
    int unlinked = 1;
    TOOL_HOOK("unlink", pids[0]);
    /* Lost after its restore and remap: the rest run, that one is not
     * known. */
    for (int i = 0; i < n; i++) pid_is_target(pids[i]);
    for (int i = 0; i < n; i++) {
        state_path(path, sizeof(path), pids[i], "holder");
        if (state_unlink(path)) unlinked = 0;
    }
    pids_unlock();
    publish_reply(rid, "resume", !unlinked ? "unknown" : ids_lost() ? "lost" : "ok", pids[0]);
    TOOL_HOOK("reported", pids[0]);
    free(fz);
    return unlinked && !ids_lost() ? 0 : 1;
}

static void cat_file(const char *name, long from)
{
    char line[512];
    FILE *fp = state_fopen(name);
    if (!fp) return;
    fseek(fp, from, SEEK_SET);
    while (fgets(line, sizeof(line), fp)) fputs(line, stdout);
    fclose(fp);
}

/* 1 if any pid has a holder marker, or whether one has cannot be told
 * (printed, result set). locked: this run holds the pids' run locks. */
static int any_marker(const int *pids, int n, int locked)
{
    for (int i = 0; i < n; i++) {
        int h, m;
        unsigned long long hs;
        char path[256];
        int g = marker_get(pids[i], &h, &hs, &m, locked);
        if (g < 0) {
            set_result("refused", "unknown", "state");
            return 1;
        }
        if (!g) continue;
        state_path(path, sizeof(path), pids[i], "holder");
        fprintf(stderr, "pid=%d already suspended (" STATE_DIR "/%s exists)\n", pids[i], path);
        set_result("refused", "suspended", "already-suspended");
        return 1;
    }
    return 0;
}

static int suspend(const int *pids, int n, unsigned timeout_ms)
{
    char log[256];
    int fds[2];

    /* Without the state directory no holder record can be read: whether
     * the pid is already suspended is not known. */
    if (state_dir() < 0) { set_result("refused", "unknown", "state"); return -1; }
    /* Never cleared here: the holder removes the marker only after a
     * completed resume or stop, so a marker still there means neither
     * completed, whether or not its holder is alive. The pid cannot be
     * proven resumed: refused, and the agent replaces the pod. Any pid's
     * marker, not only the first's. Checked before the run lock (a held
     * pid's holder keeps it: "already-suspended" says more than "busy")
     * and again under it (a holder may have written one meanwhile). */
    if (any_marker(pids, n, 0) || pids_lock(pids, n) < 0) return -1;
    TOOL_HOOK("locked", pids[0]);
    if (any_marker(pids, n, 1)) return -1;
    state_path(log, sizeof(log), pids[0], "log");
    /* Until the holder has read the pids' state, it is not known: a pid
     * can be CHECKPOINTED with no marker (full-save) or stopped (stop). */
    set_result("refused", "unknown", "internal");
    if (pipe(fds) != 0) {
        fprintf(stderr, "cannot create the pipe to the holder: %s\n", strerror(errno));
        return -1;
    }

    /* Fork before any CUDA call: CUDA is not usable across fork(). */
    pid_t child = fork();
    if (child < 0) { close(fds[0]); close(fds[1]); return -1; }
    if (child == 0) {
        close(fds[0]);
        setsid();
        int fd = state_open(log, O_WRONLY | O_CREAT | O_TRUNC);
        if (fd >= 0) { dup2(fd, 1); dup2(fd, 2); close(fd); }
        int nul = open("/dev/null", O_RDONLY);
        if (nul >= 0) { dup2(nul, 0); close(nul); }
        setvbuf(stdout, NULL, _IOLBF, 0);
        _exit(holder(pids, n, timeout_ms, fds[1]));
    }
    close(fds[1]);
    /* The holder's report: "1", or "0 <outcome> <source> <class>"; nothing
     * if it died first, which leaves the workload in a state no one knows. */
    char rep[96];
    size_t got = 0;
    for (ssize_t r; got < sizeof(rep) - 1 && (r = read(fds[0], rep + got, sizeof(rep) - 1 - got)) != 0;) {
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) break;
        got += (size_t)r;
    }
    rep[got] = 0;
    close(fds[0]);
    cat_file(log, 0);
    if (rep[0] != '1') {
        char o[16] = "", s[16] = "", c[32] = "";
        if (sscanf(rep, "0 %15s %15s %31s", o, s, c) == 3) set_result(o, s, c);
        else set_result("failed", "unknown", "holder");
        waitpid(child, NULL, 0);
        return -1;
    }
    printf("suspended; holder pid=%d (log: " STATE_DIR "/%s)\n", child, log);
    return 0;
}

static int signal_holder(const int *pids, int n, int sig, unsigned timeout_s, int vh, unsigned long long vhs);

/* The one holder of the group pids: 1 with *h, *hs (its pid and start
 * time) if pids[0] has a marker and every pid one of the same holder, and
 * the pids are all it froze; 0 if no pid has one; -1 (printed, refused)
 * otherwise. The holder is found through the first pid's marker (it wrote
 * one per pid); a marker on another pid alone is not a group this run can
 * signal, nor one it may take for unheld; and only pids[0]'s holder is
 * signalled, so a pid of another holder, or of none, would stay frozen
 * under a reported success. The holder acts on every pid it froze: a
 * request that names only some of them would change the others too. */
static int group_holder(const int *pids, int n, int *h, unsigned long long *hs)
{
    int m0 = 0, members = 0;
    for (int i = 0; i < n; i++) {
        int hi, mi;
        unsigned long long hsi;
        int g = marker_get(pids[i], &hi, &hsi, &mi, 0);
        if (g < 0) {
            set_result("refused", "unknown", "state");
            return -1;
        }
        if (i == 0) {
            m0 = g, *h = hi, *hs = hsi, members = mi;
            continue;
        }
        if (g && !m0) {
            fprintf(stderr, "pid=%d has a holder marker and pid=%d none: not the group its holder froze\n", pids[i],
                    pids[0]);
            set_result("refused", "unknown", "holder");
            return -1;
        }
        if (m0 && (!g || hi != *h || hsi != *hs)) {
            fprintf(stderr, "pid=%d is not held by pid=%d's holder: not the group its holder froze\n", pids[i],
                    pids[0]);
            set_result("refused", "unknown", "holder");
            return -1;
        }
    }
    if (!m0) return 0;
    /* The pids are distinct (main) and each carries this holder's marker. */
    if (*h > 0 && members != n) {
        fprintf(stderr, "the request names %d of the %d pids its holder froze (pid=%d's): not the group its holder "
                "froze\n", n, members, pids[0]);
        set_result("refused", "unknown", "holder");
        return -1;
    }
    return 1;
}

static int resume(const int *pids, int n, unsigned timeout_s)
{
    int h;
    unsigned long long hs;
    int g = group_holder(pids, n, &h, &hs);
    if (g < 0) return -1;
    if (g) {
        if (hold_gate) printf("--hold-gate: not for an in-place resume; launches go through at once\n");
        if (clock_at >= 0) printf("--clock-at: not for an in-place resume; ignored\n");
        /* The stop failed after the suspend: the holder resumes and opens
         * at once, so the caller learns this node was not held. */
        if (sync_open_ms) printf("sync-open: only after stop; " SYNC_OPEN_UNSYNCED "\n"), res_unsynced = 1;
        return signal_holder(pids, n, SIGUSR1, timeout_s, h, hs);
    }
    /* No holder: no other run may be suspending these pids meanwhile. */
    if (pids_lock(pids, n) < 0) return -1;
    TOOL_HOOK("locked", pids[0]);
    /* Again under the lock: a suspend may have published a marker since
     * the check above, and died. A holder keeps the lock while it holds,
     * so a marker now names none that holds the pids: what it left them
     * in is not known, and the marker stays (see suspend). */
    for (int i = 0; i < n; i++) {
        int hi, mi;
        unsigned long long hsi;
        int g = marker_get(pids[i], &hi, &hsi, &mi, 1);
        if (g < 0) {
            set_result("refused", "unknown", "state");
            return -1;
        }
        if (g) {
            fprintf(stderr, "pid=%d has a holder marker but no holder holds it (its run lock was free): state "
                    "unknown (marker kept)\n", pids[i]);
            set_result("failed", "unknown", "holder");
            return -1;
        }
    }
    return resume_unheld(pids, n);
}

/* Signal the holder vh (start time vhs) that group_holder validated: it
 * must still be the one pids[0]'s marker names, or another holder would
 * get a request meant for the group checked. The signal goes through a
 * pidfd opened after that check and checked again (start time): from
 * then on it names that process, so a holder that exits is never
 * replaced by another process with its pid number. Without pidfds the
 * holder is not signalled at all. The request carries a random id (the
 * signal's value); its reply, req-<id>.reply, says the operation and the
 * id, and only this caller reads and removes it. */
static int signal_holder_locked(const int *pids, int sig, unsigned timeout_s, int vh, unsigned long long vhs)
{
    const char *op = sig == SIGUSR2 ? "stop" : "resume";
    char path[256], reply[64], log[256];
    state_path(path, sizeof(path), pids[0], "holder");
    state_path(log, sizeof(log), pids[0], "log");

    int holder_pid = 0, members = 0;
    unsigned long long hstart = 0, now = 0;
    TOOL_HOOK("checked", pids[0]);
    int g = marker_get(pids[0], &holder_pid, &hstart, &members, 0);
    if (g < 0) {
        set_result("refused", "unknown", "state");
        return -1;
    }
    if (!g) {
        fprintf(stderr, "pid=%d is not suspended (no " STATE_DIR "/%s)\n", pids[0], path);
        set_result("refused", "unknown", "holder");
        return -1;
    }
    if (holder_pid != vh || hstart != vhs) {
        fprintf(stderr, "pid=%d's holder changed since its group was checked (pid=%d, now pid=%d): refused\n", pids[0],
                vh, holder_pid);
        set_result("refused", "unknown", "holder");
        return -1;
    }
    /* The holder by pid and start time: its pid number may name another
     * process now, which must not be signalled. The marker stays (see
     * suspend): what the holder left the pids in is not known, and no
     * later run may take them for resumed. */
#define HOLDER_GONE "holder for pid=%d is gone; pids are no longer frozen, state unknown (marker kept)\n"
    if (holder_pid <= 0 || !hstart || pid_start(holder_pid, &now) < 0 || now != hstart) {
        fprintf(stderr, HOLDER_GONE, pids[0]);
        set_result("failed", "unknown", "holder");
        return -1;
    }
    uintptr_t rid = 0;
    /* The syscall, not glibc's getrandom (2.25): the tool runs on glibc 2.17. */
    if (syscall(SYS_getrandom, &rid, sizeof(rid), 0) != (long)sizeof(rid)) {
        fprintf(stderr, "cannot draw a request id: %s; the holder is not signalled\n", strerror(errno));
        set_result("refused", "suspended", "internal");
        return -1;
    }
    rid |= 1;  /* 0 is a plain kill's */
    reply_name(reply, sizeof(reply), rid);
    int pfd = (int)syscall(SYS_pidfd_open, holder_pid, 0);
    if (pfd < 0 && errno == ESRCH) {
        fprintf(stderr, HOLDER_GONE, pids[0]);
        set_result("failed", "unknown", "holder");
        return -1;
    }
    if (pfd < 0) {
        fprintf(stderr, "cannot open a pidfd for holder pid=%d: %s; it is signalled only through one, never by pid "
                "number: not signalled, it still holds the pids\n", holder_pid, strerror(errno));
        set_result("refused", "suspended", "holder");
        return -1;
    }
    /* The pid number may have been reused between the check and the open. */
    if (pid_start(holder_pid, &now) < 0 || now != hstart) {
        close(pfd);
        fprintf(stderr, HOLDER_GONE, pids[0]);
        set_result("failed", "unknown", "holder");
        return -1;
    }

    expire_replies();
    struct stat st;
    long log_off = state_dir() >= 0 && fstatat(state_dir(), log, &st, AT_SYMLINK_NOFOLLOW) == 0 ? (long)st.st_size : 0;
    set_result("failed", "unknown", "holder");
    siginfo_t si;
    memset(&si, 0, sizeof(si));
    si.si_signo = sig;
    si.si_code = SI_QUEUE;
    si.si_pid = getpid();
    si.si_uid = getuid();
    si.si_value.sival_ptr = (void *)rid;
    TOOL_HOOK_PATH("send", reply);
    TOOL_HOOK("send", pids[0]);
    long sent = syscall(SYS_pidfd_send_signal, pfd, sig, &si, 0);
    int e = errno;
    close(pfd);
    if (sent != 0) {
        if (e == ESRCH) {
            fprintf(stderr, HOLDER_GONE, pids[0]);
            return -1;
        }
        fprintf(stderr, "cannot signal holder pid=%d through its pidfd: %s; not signalled, it still holds the pids\n",
                holder_pid, strerror(e));
        set_result("refused", "suspended", "holder");
        return -1;
    }
#undef HOLDER_GONE
    TOOL_HOOK("sent", pids[0]);
    char buf[64] = "", word[16] = "", rop[16] = "";
    unsigned long long got = 0;
    for (unsigned waited = 0;; waited++) {
        FILE *fp = state_fopen(reply);
        if (fp) {
            if (!fgets(buf, sizeof(buf), fp)) buf[0] = 0;
            fclose(fp);
            if (sscanf(buf, "%15s %15s %llx", word, rop, &got) == 3 && !strcmp(rop, op) && got == (unsigned long long)rid)
                break;
            TOOL_HOOK("mismatch", pids[0]);
        }
        if (waited >= timeout_s * 10) {
            fprintf(stderr, "holder timed out%s\n", fp ? " (the reply there is not this request's)" : "");
            state_unlink(reply);
            return -1;
        }
        usleep(100000);
    }
    cat_file(log, log_off);
    state_unlink(reply);
    if (!strcmp(word, "unknown")) {
        fprintf(stderr, "holder %s the pids, but its marker could not be removed: state unknown\n",
                sig == SIGUSR2 ? "stopped" : "resumed");
        set_result("failed", "unknown", "holder");
        return -1;
    }
    if (!strcmp(word, "lost")) {
        fprintf(stderr, "a pid the holder held failed its identity check (it is gone, or its number names another "
                "process): nothing was done to it, state unknown\n");
        res_group_lost = 1;  /* the others stay held: not "exited", even if it was reaped */
        set_result("failed", "unknown", "state");
        return -1;
    }
    if (!strcmp(word, "replace")) {
        /* The CUDA restore may have run (a UCX load failed after it): no
         * CUDA state is claimed. */
        fprintf(stderr, "holder reported failure; pids stay frozen" REPLACE_NOTE "\n");
        set_result("failed", "unknown", "restore");
        return -1;
    }
    if (strcmp(word, "ok") != 0) {
        /* A stop not confirmed: the holder has detached and exited, and a
         * pid may run; no holder keeps the freeze. A failed resume: the
         * live holder keeps the pids frozen and CHECKPOINTED. */
        if (sig == SIGUSR2)
            fprintf(stderr, "holder could not tell that every pid stopped; it has exited: state unknown\n");
        else
            fprintf(stderr, "holder reported failure; pids stay frozen + CHECKPOINTED (retry)\n");
        set_result("failed", sig == SIGUSR2 ? "unknown" : "suspended", sig == SIGUSR2 ? "holder" : "restore");
        return -1;
    }
    return 0;
}

/* Standard signals can coalesce, losing a request id. Allow one caller
 * from the identity check through the reply. group_holder checked the
 * whole group, so even callers listing its members in another order lock
 * the same marker. The next holder writes a new marker. A caller that
 * exits or times out leaves no lock behind. */
static int signal_holder(const int *pids, int n, int sig, unsigned timeout_s, int vh, unsigned long long vhs)
{
    int first = pids[0];
    for (int i = 1; i < n; i++)
        if (pids[i] < first) first = pids[i];
    char path[64];
    state_path(path, sizeof(path), first, "holder");
    int fd = state_open(path, O_RDONLY | O_NONBLOCK);
    if (fd < 0) {
        int e = errno;
        fprintf(stderr, "cannot open holder marker %s: %s\n", path, strerror(e));
        set_result("refused", "unknown", e == ENOENT ? "holder" : "state");
        return -1;
    }
    if (try_state_lock(fd) != 0) {
        int e = errno;
        close(fd);
        fprintf(stderr, "cannot lock holder marker %s: %s\n", path, strerror(e));
        set_result("refused", "unknown", e == EWOULDBLOCK ? "busy" : "internal");
        return -1;
    }
    int r = signal_holder_locked(pids, sig, timeout_s, vh, vhs);
    close(fd);
    return r;
}

static int parse_pid(const char *s, int *out)
{
    char *end;
    errno = 0;
    long v = strtol(s, &end, 10);
    if (errno || *end || v <= 0 || v > 0x7fffffff) return -1;
    *out = (int)v;
    return 0;
}

/* ── Chunk cache (see --cache) ────────────────────────────────────────── */

#define CHUNK_MAX (64UL << 20)  /* libnvsnap_gpushare's STAGE_SIZE */

static int cmp_str(const void *a, const void *b) { return strcmp(*(char *const *)a, *(char *const *)b); }

struct prefetch { const char *store, *cache; char **hashes; int n, next; size_t copied, cached, failed; pthread_mutex_t mu; };

static void chunk_file(const char *root, const char *hash, char *out, size_t n)
{
    snprintf(out, n, "%s/chunks/%.2s/%s", root, hash, hash);
}

static int open_direct(const char *path, int flags)
{
    int fd = open(path, flags | O_DIRECT | O_CLOEXEC, 0644);
    return fd >= 0 || errno == EEXIST ? fd : open(path, flags | O_CLOEXEC, 0644);
}

/* Read up to len bytes (wr: write len bytes) of buf; returns the count.
 * Some filesystems accept O_DIRECT at open and fail the I/O with EINVAL:
 * carry on buffered. */
static ssize_t full_io(int fd, int wr, char *buf, size_t len)
{
    size_t done = 0;
    while (done < len) {
        ssize_t k = wr ? write(fd, buf + done, len - done) : read(fd, buf + done, len - done);
        int fl;
        if (k < 0 && errno == EINVAL && (fl = fcntl(fd, F_GETFL)) >= 0 && (fl & O_DIRECT) &&
            fcntl(fd, F_SETFL, fl & ~O_DIRECT) == 0) continue;
        if (k < 0 && errno == EINTR) continue;
        if (k < 0) return -1;
        if (k == 0) break;
        done += k;
    }
    return done;
}

/* Create a temp file next to dst, under a random name: writers in other
 * pods (same pids, other pid namespaces) share the cache. */
static int open_tmp(const char *dst, char *tmp, size_t n, int direct)
{
    for (int i = 0; i < 8; i++) {
        unsigned long long r;
        /* the system call, not the glibc 2.25 wrapper: the binaries run in
         * workload images back to glibc 2.17 */
        if (syscall(SYS_getrandom, &r, sizeof(r), 0) != (long)sizeof(r)) return -1;
        snprintf(tmp, n, "%s.%016llx.tmp", dst, r);
        int fd = direct ? open_direct(tmp, O_WRONLY | O_CREAT | O_EXCL)
                        : open(tmp, O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0644);
        if (fd >= 0 || errno != EEXIST) return fd;
    }
    return -1;
}

static void *prefetch_thread(void *arg)
{
    struct prefetch *p = arg;
    void *buf;
    if (posix_memalign(&buf, 4096, CHUNK_MAX)) return NULL;
    for (;;) {
        pthread_mutex_lock(&p->mu);
        int i = p->next++;
        pthread_mutex_unlock(&p->mu);
        if (i >= p->n) break;
        char src[1024], dst[1024], tmp[1100];
        chunk_file(p->cache, p->hashes[i], dst, sizeof(dst));
        if (access(dst, F_OK) == 0) { __atomic_add_fetch(&p->cached, 1, __ATOMIC_RELAXED); continue; }
        chunk_file(p->store, p->hashes[i], src, sizeof(src));
        int in = open_direct(src, O_RDONLY);
        ssize_t len = in < 0 ? -1 : full_io(in, 0, buf, CHUNK_MAX);
        if (in >= 0) close(in);
        *strrchr(dst, '/') = 0;  /* <cache>/chunks/xx: create both levels */
        *strrchr(dst, '/') = 0;
        mkdir(dst, 0755);
        dst[strlen(dst)] = '/';
        mkdir(dst, 0755);
        dst[strlen(dst)] = '/';
        int out = len > 0 ? open_tmp(dst, tmp, sizeof(tmp), len % 4096 == 0) : -1;
        ssize_t w = out >= 0 ? full_io(out, 1, buf, len) : 0;
        /* synced before the rename: a crash never leaves a torn chunk under its name */
        if (out >= 0 && w == len && fdatasync(out) != 0) w = -1;
        if (out >= 0) close(out);
        if (len <= 0 || out < 0 || w < len || rename(tmp, dst) != 0) {
            if (out >= 0) unlink(tmp);
            fprintf(stderr, "prefetch %s failed\n", p->hashes[i]);
            __atomic_add_fetch(&p->failed, 1, __ATOMIC_RELAXED);
            continue;
        }
        __atomic_add_fetch(&p->copied, (size_t)len, __ATOMIC_RELAXED);
    }
    free(buf);
    return NULL;
}

/* Copy every chunk of checkpoint ckpt (its gpu-*.chunks lists) from store
 * into cache, with 16 threads. */
static int cache_prefetch(const char *store, const char *ckpt, const char *cache)
{
    struct prefetch p = { .store = store, .cache = cache, .mu = PTHREAD_MUTEX_INITIALIZER };
    int cap = 0;
    DIR *d = opendir(ckpt);
    if (!d) { fprintf(stderr, "%s: %s\n", ckpt, strerror(errno)); return -1; }
    struct dirent *e;
    while ((e = readdir(d))) {
        size_t l = strlen(e->d_name);
        if (l < 7 || strcmp(e->d_name + l - 7, ".chunks")) continue;
        char path[1024], line[128];
        snprintf(path, sizeof(path), "%s/%s", ckpt, e->d_name);
        FILE *fp = fopen(path, "r");
        while (fp && fgets(line, sizeof(line), fp)) {
            line[strcspn(line, "\n")] = 0;
            if (strlen(line) != 32) continue;
            if (p.n == cap) p.hashes = realloc(p.hashes, (cap = cap ? 2 * cap : 1024) * sizeof(char *));
            p.hashes[p.n++] = strdup(line);
        }
        if (fp) fclose(fp);
    }
    closedir(d);
    qsort(p.hashes, p.n, sizeof(char *), cmp_str);
    int u = 0;
    for (int i = 0; i < p.n; i++) if (!u || strcmp(p.hashes[i], p.hashes[u - 1])) p.hashes[u++] = p.hashes[i];
    p.n = u;
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    pthread_t t[16];
    for (int i = 0; i < 16; i++) pthread_create(&t[i], NULL, prefetch_thread, &p);
    for (int i = 0; i < 16; i++) pthread_join(t[i], NULL);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double secs = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    printf("prefetched %zu MiB of %d chunk(s) in %.1fs (%.1f GB/s), %zu already cached, %zu failed\n",
           p.copied >> 20, p.n, secs, p.copied / secs / 1e9, p.cached, p.failed);
    return p.failed ? -1 : 0;
}

struct centry { time_t mtime; off_t size; char *path; };

static int cmp_mtime(const void *a, const void *b)
{
    const struct centry *x = a, *y = b;
    return x->mtime < y->mtime ? -1 : x->mtime > y->mtime;
}

/* Evict least recently used chunks (mtime: libnvsnap_gpushare touches a chunk
 * on every cache hit) once the cache exceeds max bytes, down to 80% of it;
 * chunks used in the last 10 minutes stay (a restore may be reading them).
 * Leftover temp files older than an hour go too. */
static int cache_gc(const char *cache, unsigned long long max)
{
    char top[1024];
    snprintf(top, sizeof(top), "%s/chunks", cache);
    DIR *d = opendir(top);
    if (!d) { fprintf(stderr, "%s: %s\n", top, strerror(errno)); return -1; }
    struct centry *v = NULL;
    int n = 0, cap = 0, tmps = 0;
    unsigned long long total = 0;
    time_t now = time(NULL);
    struct dirent *e;
    while ((e = readdir(d))) {
        if (e->d_name[0] == '.') continue;
        char sub[1300];
        snprintf(sub, sizeof(sub), "%s/%s", top, e->d_name);
        DIR *sd = opendir(sub);
        struct dirent *f;
        while (sd && (f = readdir(sd))) {
            if (f->d_name[0] == '.') continue;
            char path[1600];
            struct stat st;
            snprintf(path, sizeof(path), "%s/%s", sub, f->d_name);
            if (stat(path, &st) != 0) continue;
            if (strstr(f->d_name, ".tmp")) {
                if (now - st.st_mtime > 3600 && unlink(path) == 0) tmps++;
                continue;
            }
            if (n == cap) v = realloc(v, (cap = cap ? 2 * cap : 1024) * sizeof(*v));
            v[n++] = (struct centry){ st.st_mtime, st.st_size, strdup(path) };
            total += st.st_size;
        }
        if (sd) closedir(sd);
    }
    closedir(d);
    unsigned long long freed = 0, before = total;
    int gone = 0;
    if (total > max) {
        qsort(v, n, sizeof(*v), cmp_mtime);
        for (int i = 0; i < n && total > max / 10 * 8; i++) {
            if (now - v[i].mtime < 600) break;  /* sorted: the rest are newer */
            if (unlink(v[i].path) == 0) { total -= v[i].size; freed += v[i].size; gone++; }
        }
    }
    printf("cache %s: %d chunk(s), %llu GiB -> %llu GiB (limit %llu GiB): evicted %d chunk(s), %llu GiB; "
           "removed %d stale temp file(s)\n", cache, n, before >> 30, total >> 30, max >> 30, gone, freed >> 30, tmps);
    for (int i = 0; i < n; i++) free(v[i].path);
    free(v);
    return 0;
}

static void usage(const char *prog)
{
    fprintf(stderr,
        "Usage: %s [--timeout-ms N] <action> <pid> [pid ...]\n"
        "Actions: state, lock, checkpoint, restore, unlock\n"
        "         full-save    (lock all, then checkpoint all; rollback on failure)\n"
        "         full-restore (restore all, then unlock all)\n"
        "         suspend      (full-save + freeze CPU threads until resume)\n"
        "         stop         (after suspend: leave pids SIGSTOPped for CRIU dump)\n"
        "         resume       (restore + unlock all, then thaw)\n"
        "         open         (after resume --hold-gate: let the pids' GPU launches through)\n"
        "         mx-pause     (before suspend: ModelExpress drops its NIXL/RDMA state)\n"
        "         mx-resume    (after open: ModelExpress registers and republishes again)\n"
        "         nixl-pause   (before suspend: vLLM's NIXL KV connector drops its RDMA state)\n"
        "         nixl-resume  (after open: the connector comes back under a new engine id)\n"
        "         gpus [FILE]  (print or write the visible GPU UUIDs, for --gpu-map)\n"
        "         probe        (is the one visible GPU usable? prints ok or the failing\n"
        "                       step and CUDA error; exit 0, 2 on a failure, 1 if it cannot ask)\n"
        "--libcuda PATH: (probe) the driver library to load (default libcuda.so.1)\n"
        "--host H: (mx-resume, nixl-resume) the address peers reach this pod at (its IP)\n"
        "--timeout-ms N: lock timeout per pid (default 10000, 0 = wait forever; not with --fabric-map)\n"
        "--gpu-map FILE: restore GPUs listed in FILE onto the GPUs visible here\n"
        "--store S --ckpt-dir C: (suspend) libnvsnap_gpushare processes save GPU memory\n"
        "         to chunk store S; C lists the chunks of this checkpoint\n"
        "--cache DIR: (suspend, resume) node-local cache of the chunk store\n"
        "--fabric-map DIR: (suspend, resume) multi-node NVLink: after load, write the new\n"
        "         fabric handles to DIR/out and wait for DIR/in, all nodes' out merged\n"
        "--hold-gate: (resume after CRIU restore) thaw with GPU launches held until open\n"
        "--sync-open MS: (resume after stop, with --fabric-map) hold the GPU launches,\n"
        "         write DIR/resumed and open on DIR/o, or anyway after MS; (suspend) the\n"
        "         same for its rollback after a release\n"
        "--memory-vote MS: (suspend, with --fabric-map) after release and the lock, vote on\n"
        "         host memory in DIR/m (the driver claims it as DIR/mc) and wait for DIR/md; on abort\n"
        "         roll back with the launches held until every node resumed\n"
        "         (DIR/resumed, DIR/o), or anyway after MS\n"
        "--clock-at NS: (resume after CRIU restore) thaw once the pids' CLOCK_MONOTONIC\n"
        "         reaches NS, the value CRIU dumped\n"
        "Cache:   cache-prefetch STORE CKPT-DIR CACHE | cache-gc CACHE MAX-GiB\n"
        "Multi-GPU: pass all ranks in one call, e.g.:\n"
        "  %s full-save 503 504 505 508\n", prog, prog);
}

/* One run of the tool; main prints its result line (finish_result). */
static int run(int argc, char **argv)
{
    unsigned timeout_ms = 10000;
    int argi = 1;

    /* The verb first, as the loop below finds it: a usage refusal in the
     * options reports where this verb leaves the workload (finish_result). */
    static const char *const valued[] = {"--timeout-ms", "--clock-at", "--gpu-map", "--store", "--ckpt-dir", "--cache",
                                         "--fabric-map", "--sync-open", "--memory-vote", "--libcuda", "--host", NULL};
    for (int i = 1; i < argc; i++) {
        int known = 0;
        for (int k = 0; valued[k] && !known; k++) known = !strcmp(argv[i], valued[k]);
        if (i + 1 < argc && !strcmp(argv[i], "--hold-gate")) continue;
        if (i + 1 < argc && known) { i++; continue; }
        res_verb = res_pick(argv[i], res_verbs, "");  /* an unknown option ends the options, as below */
        break;
    }

    while (argi + 1 < argc && strncmp(argv[argi], "--", 2) == 0) {
        if (strcmp(argv[argi], "--hold-gate") == 0) {
            hold_gate = 1;
            argi++;
            continue;
        }
        if (strcmp(argv[argi], "--timeout-ms") == 0)
            timeout_ms = (unsigned)strtoul(argv[argi + 1], NULL, 10);
        else if (strcmp(argv[argi], "--clock-at") == 0)
            clock_at = strtoll(argv[argi + 1], NULL, 10);
        else if (strcmp(argv[argi], "--gpu-map") == 0)
            gpu_map_file = argv[argi + 1];
        else if (strcmp(argv[argi], "--store") == 0)
            store_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--ckpt-dir") == 0)
            ckpt_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--cache") == 0)
            cache_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--fabric-map") == 0)
            fabric_dir = argv[argi + 1];
        else if (strcmp(argv[argi], "--sync-open") == 0) {
            char *end;
            errno = 0;
            unsigned long v = strtoul(argv[argi + 1], &end, 10);
            if (errno || end == argv[argi + 1] || *end || argv[argi + 1][0] == '-' || v == 0 || v > 86400000UL) {
                fprintf(stderr, "--sync-open needs a number of milliseconds above 0, not %s\n", argv[argi + 1]);
                return 1;
            }
            sync_open_ms = (unsigned)v;
        }
        else if (strcmp(argv[argi], "--memory-vote") == 0) {
            char *end;
            errno = 0;
            unsigned long v = strtoul(argv[argi + 1], &end, 10);
            if (errno || end == argv[argi + 1] || *end || argv[argi + 1][0] == '-' || v == 0 || v > 86400000UL) {
                fprintf(stderr, "--memory-vote needs a number of milliseconds above 0, not %s\n", argv[argi + 1]);
                return 1;
            }
            memory_vote_ms = (unsigned)v;
        }
        else if (strcmp(argv[argi], "--libcuda") == 0)
            libcuda_path = argv[argi + 1];
        else if (strcmp(argv[argi], "--host") == 0)
            mx_host = argv[argi + 1];
        else
            break;
        argi += 2;
    }
    if (argi < argc) res_verb = res_pick(argv[argi], res_verbs, "");
    if (!store_dir != !ckpt_dir) {
        fprintf(stderr, "--store and --ckpt-dir go together\n");
        return 1;
    }
    /* A node that votes must give up shortly after the driver does. With no
     * deadline it would hold its ranks forever if the driver never answers;
     * with one shorter than the driver's, it would roll back while the driver
     * can still send "go" to the other nodes. */
    if (fabric_dir && timeout_ms == 0) {
        fprintf(stderr, "--fabric-map needs --timeout-ms above 0\n");
        return 1;
    }
    /* Only the driver of a fabric session answers DIR/resumed; after
     * --hold-gate the caller sends "open" itself. */
    if (sync_open_ms && !fabric_dir) {
        fprintf(stderr, "--sync-open goes with --fabric-map\n");
        return 1;
    }
    if (sync_open_ms && hold_gate) {
        fprintf(stderr, "--sync-open does not go with --hold-gate\n");
        return 1;
    }
    /* The memory vote is a fabric session's, and only suspend releases. */
    if (memory_vote_ms && (!fabric_dir || argi >= argc || strcmp(argv[argi], "suspend"))) {
        fprintf(stderr, "--memory-vote goes with --fabric-map and suspend\n");
        return 1;
    }
    if (sync_open_ms && (argi >= argc || (strcmp(argv[argi], "resume") && strcmp(argv[argi], "suspend")))) {
        fprintf(stderr, "--sync-open goes with resume or suspend\n");
        return 1;
    }

    res_started = 1;
    if (argc - argi == 4 && strcmp(argv[argi], "cache-prefetch") == 0)
        return cache_prefetch(argv[argi + 1], argv[argi + 2], argv[argi + 3]) ? 1 : 0;
    if (argc - argi == 3 && strcmp(argv[argi], "cache-gc") == 0)
        return cache_gc(argv[argi + 1], strtoull(argv[argi + 2], NULL, 10) << 30) ? 1 : 0;
    if (argc - argi == 1 && strcmp(argv[argi], "probe") == 0) {
        res_none = 1;
        return probe();
    }
    if (argi < argc && strcmp(argv[argi], "gpus") == 0) {
        /* gpus [FILE]: the caller can keep the map out of the workload's filesystem. */
        CUuuid u[MAX_GPUS];
        char str[41];
        FILE *out = argc - argi > 1 ? fopen(argv[argi + 1], "w") : stdout;
        if (!out) { fprintf(stderr, "%s: %s\n", argv[argi + 1], strerror(errno)); return 1; }
        if (load_api(NULL, 0) < 0) return 1;
        int n = visible_gpus(u, MAX_GPUS);
        if (n < 0) { fprintf(stderr, "cannot query GPUs\n"); return 1; }
        for (int i = 0; i < n; i++) { uuid_str(&u[i], str); fprintf(out, "%s\n", str); }
        return fclose(out) == 0 ? 0 : 1;
    }
    if (argc - argi < 2) { usage(argv[0]); set_result("refused", fail_source(), "usage"); return 1; }

    const char *action = argv[argi++];
    int n = argc - argi;
    int *pids = malloc(n * sizeof(int));
    for (int i = 0; i < n; i++) {
        if (parse_pid(argv[argi + i], &pids[i]) < 0) {
            fprintf(stderr, "Invalid pid: %s\n", argv[argi + i]);
            free(pids);
            set_result("refused", fail_source(), "usage");
            return 1;
        }
        /* A pid twice: one run lock and one marker each, so every verb
         * would act on it twice. */
        for (int j = 0; j < i; j++)
            if (pids[j] == pids[i]) {
                fprintf(stderr, "pid %d is given twice\n", pids[i]);
                free(pids);
                set_result("refused", fail_source(), "usage");
                return 1;
            }
    }
    /* A copy for finish_result's "exited" check, which runs after pids is freed. */
    static int kept[4096];
    res_n = n < 4096 ? n : 4096;
    memcpy(kept, pids, res_n * sizeof(int));
    res_pids = kept;

    int failures = 0;

    /* suspend forks and resume may only signal: no CUDA init here. */
    if (strcmp(action, "suspend") == 0) {
        failures = suspend(pids, n, timeout_ms) < 0;
        free(pids);
        return failures;
    }
    if (strcmp(action, "resume") == 0) {
        failures = resume(pids, n, 600) < 0;
        free(pids);
        return failures;
    }
    if (strcmp(action, "open") == 0) {
        failures = open_all(pids, n) < 0;
        if (failures) set_result("failed", "suspended", "open");
        free(pids);
        return failures;
    }
    if (!strcmp(action, "mx-pause") || !strcmp(action, "mx-resume") ||
        !strcmp(action, "nixl-pause") || !strcmp(action, "nixl-resume")) {
        /* "mx-pause" -> "mx pause", "nixl-resume" -> "nixl resume [HOST]" */
        const char *dash = strchr(action, '-');
        int kind = (int)(dash - action), pause = dash[1] == 'p';
        char cmd[300];
        if (mx_host && pause) {
            fprintf(stderr, "--host goes with %.*s-resume\n", kind, action);
            free(pids);
            set_result("refused", fail_source(), "usage");
            return 1;
        }
        snprintf(cmd, sizeof(cmd), "%.*s %s%s%s", kind, action, pause ? "pause" : "resume",
                 mx_host ? " " : "", mx_host ? mx_host : "");
        failures = ctl_all_par(pids, n, cmd) < 0;
        if (failures) set_result("failed", "suspended", "ctl");
        /* A pid that paused would serve nothing until resumed. */
        if (failures && pause) {
            fprintf(stderr, "%s failed: resuming every pid\n", action);
            snprintf(cmd, sizeof(cmd), "%.*s resume", kind, action);
            set_result("failed", ctl_all_par(pids, n, cmd) < 0 ? "suspended" : "resumed", "ctl");
        }
        free(pids);
        return failures;
    }
    if (strcmp(action, "stop") == 0) {
        int h;
        unsigned long long hs;
        int g = group_holder(pids, n, &h, &hs);
        if (!g) {
            fprintf(stderr, "pid=%d is not suspended (no holder marker)\n", pids[0]);
            set_result("refused", "unknown", "holder");
        }
        failures = g <= 0 || signal_holder(pids, n, SIGUSR2, 60, h, hs) < 0;
        free(pids);
        return failures;
    }

    /* The verbs below that change the pids' CUDA state. */
    static const char *const changes[] = {"full-save", "full-restore", "lock", "checkpoint", "restore", "unlock", NULL};
    int change = 0;
    for (int i = 0; changes[i]; i++) change |= !strcmp(action, changes[i]);
    if (change && pids_lock(pids, n) < 0) {
        free(pids);
        return 1;
    }
    /* Every CUDA call below names a pid by number: each pid's identity
     * (start time) is recorded now and checked again just before each
     * call (pid_is_target); a pid that fails is never named again. An
     * unknown verb is refused below, as usage. */
    if (*res_verb && targets_record(pids, n, 0) < 0) {  /* -2 only: no pidfd is asked for */
        free(pids);
        set_result("refused", "unknown", "state");  /* a pid whose identity cannot be read is not known */
        return 1;
    }
    if (load_api(pids, n) < 0) {
        free(pids);
        set_result("refused", fail_source(), "cuda");
        return 1;
    }

    if (strcmp(action, "full-save") == 0) {
        failures = full_save(pids, n, timeout_ms) < 0;
    } else if (strcmp(action, "full-restore") == 0) {
        failures = full_restore(pids, n) < 0;
        if (failures) set_result("failed", "suspended", "restore");
    } else if (strcmp(action, "lock") == 0) {
        failures = lock_all(pids, n, timeout_ms) < 0;
    } else if (strcmp(action, "state") == 0 || strcmp(action, "checkpoint") == 0 ||
               strcmp(action, "restore") == 0 || strcmp(action, "unlock") == 0) {
        for (int i = 0; i < n; i++) {
            int r = 0;
            if (action[0] == 's') {
                CUprocessState s;
                r = get_state(pids[i], &s);
                if (r == 0) printf("pid=%d state=%s\n", pids[i], state_name(s));
                /* Never "resumed": a stopped pid serves nothing, and a
                 * failed query says nothing; unknown wins over suspended. */
                if (r == -2 && !(res_source && !strcmp(res_source, "unknown")))
                    set_result("failed", "suspended", "state");
                else if (r == -1)
                    set_result("failed", "unknown", "cuda");
                /* FAILED: an uncorrectable error; the process cannot run
                 * again. A failure, never "ok". */
                if (r == 0 && s == CU_PROCESS_STATE_FAILED) {
                    set_result("failed", "unknown", "cuda");
                    r = -1;
                }
                /* CUDA RUNNING but stopped (SIGSTOP, a holder's freeze) or
                 * held (a marker): it serves nothing. */
                int h, m, fr = r == 0 ? pid_frozen(pids[i]) : 0;
                unsigned long long hs;
                if (r == 0 && fr < 0) {
                    set_result("failed", "unknown", "state");
                    r = -1;
                }
                /* A marker that cannot be looked up proves nothing either way. */
                int held = r == 0 && !fr ? marker_get(pids[i], &h, &hs, &m, 0) : 0;
                if (held < 0) {
                    set_result("failed", "unknown", "state");
                    r = -1;
                }
                if (r == 0 && (fr || held)) res_ok_source = "suspended";
                /* The least running pid's state: suspended, then locked. */
                if (r == 0 && s == CU_PROCESS_STATE_CHECKPOINTED) res_ok_source = "suspended";
                else if (r == 0 && s == CU_PROCESS_STATE_LOCKED && !res_ok_source) res_ok_source = "locked";
            } else if (action[0] == 'c') {
                r = do_checkpoint(pids[i]);
            } else if (action[0] == 'r') {
                r = do_restore(pids[i]);
            } else {
                r = do_unlock(pids[i]);
            }
            if (r < 0) failures++;
        }
    } else {
        fprintf(stderr, "Unknown action: %s\n", action);
        usage(argv[0]);
        free(pids);
        set_result("refused", fail_source(), "usage");
        return 1;
    }

    free(pids);
    return failures > 0 ? 1 : 0;
}

int main(int argc, char **argv)
{
    setvbuf(stdout, NULL, _IOLBF, 0); /* keep stdout/stderr ordered in logs */
    int rc = run(argc, argv);
    return res_none ? rc : finish_result(rc);
}
