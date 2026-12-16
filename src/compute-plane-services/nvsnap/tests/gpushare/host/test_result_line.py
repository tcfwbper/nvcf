#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nvsnap-gpu-suspend ends every run with one machine-readable result line
on stderr, and its exit status follows that line's outcome.

The line is `nvsnap-result v1 {"verb":…,"outcome":…,"source":…,"class":…}`
(docs/design/GPUSHARE.md, "Result line"). The exit status is 0 for "ok",
10 for "refused", 20 for "failed" with the source "resumed", and 30 for
"failed" with the source in any other state. The agent reads the line
instead of the tool's text (internal/agent/gpushare_result.go); the text
lines stay, for agents that predate the line.

No GPU: the tool is built against a stub libcuda.so.1 whose checkpoint
calls fail on demand (STUB_FAIL lists the steps that fail), and the fake
rank of test_sync_open answers its control socket. The test checks, for
every outcome, the line and the exit status:

  * ok: a suspend (source suspended), a stop (suspended), a resume through
    the holder and a resume after stop (resumed);
  * refused: a usage error, an unknown action, a second suspend of a
    suspended pid, a run on a pid another run is suspending (busy), a
    stop with no holder, a pid that does not exist (source exited);
  * ok for `state`: the state it saw (resumed, locked or suspended);
  * failed, source resumed: a lock that fails and is rolled back, a
    quiesce that fails and every rank resumed;
  * failed, source suspended: a lock that fails and whose rollback fails
    too, and a resume after stop whose CUDA restore fails;
  * failed, source unknown: a quiesce that fails and a rank that does not
    resume (its launches stay held);

and that the line is the last line of stderr, printed once, valid JSON,
and that the text an older agent matches is still printed.

Run: python3 -I tests/gpushare/host/test_result_line.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import fcntl
import json
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_sync_open import CUDA_INC, RANK, SRC  # noqa: E402

PREFIX = "nvsnap-result "

# One process's checkpoint state, kept by the process that drives it and
# starting at STUB_STATE (default RUNNING; a resume after stop starts
# CHECKPOINTED); a step named in STUB_FAIL fails (a failed lock still
# leaves the process LOCKED, as a lock that timed out on one rank can).
STUB = r"""
#include <stdlib.h>
#include <string.h>
typedef int CUresult;
enum { RUNNING = 0, LOCKED = 1, CHECKPOINTED = 2, FAILED = 3 };  /* CUprocessState */
static int state = RUNNING;
__attribute__((constructor)) static void init(void) { const char *s = getenv("STUB_STATE"); if (s) state = atoi(s); }
static int fails(const char *step) { const char *f = getenv("STUB_FAIL"); return f && strstr(f, step); }
#include <unistd.h>
#include <stdio.h>
/* STUB_LOG: every call that names a pid appends "<verb> <pid> <armed>",
 * armed 1 while $PF_ARM exists (the PROCFAKE switch). */
static void logc(const char *verb, int pid)
{
    const char *l = getenv("STUB_LOG"), *arm = getenv("PF_ARM");
    FILE *f = l ? fopen(l, "a") : NULL;
    if (!f) return;
    fprintf(f, "%s %d %d\n", verb, pid, arm && access(arm, F_OK) == 0);
    fclose(f);
}
/* STUB_FAIL "holderdies": the suspend holder (the only caller of cuInit
 * in a suspend) dies before it reports. */
CUresult cuInit(unsigned f) { (void)f; if (fails("holderdies")) _exit(9); return 0; }
CUresult cuGetErrorName(CUresult r, const char **s) { *s = r ? "stub error" : "CUDA_SUCCESS"; return 0; }
/* STUB_LOCK_MARK: the lock creates this file, then waits until it is
 * removed (at most 20 s): a run held in its lock. */
#include <stdio.h>
static void lock_wait(void)
{
    const char *m = getenv("STUB_LOCK_MARK");
    FILE *f = m ? fopen(m, "w") : NULL;
    if (!f) return;
    fclose(f);
    for (int i = 0; i < 2000 && access(m, F_OK) == 0; i++) usleep(10000);
}
CUresult cuCheckpointProcessLock(int pid, void *a)
{
    (void)a; logc("lock", pid); lock_wait();
    if (fails("lockdead")) { state = FAILED; return 1; }
    state = LOCKED; return fails("lock") ? 1 : 0;
}
CUresult cuCheckpointProcessCheckpoint(int pid, void *a)
{ (void)a; logc("checkpoint", pid); if (fails("checkpoint")) return 1; state = CHECKPOINTED; return 0; }
CUresult cuCheckpointProcessRestore(int pid, void *a)
{ (void)a; logc("restore", pid); if (fails("restore")) return 1; state = LOCKED; return 0; }
CUresult cuCheckpointProcessUnlock(int pid, void *a)
{ (void)a; logc("unlock", pid); if (fails("unlock")) return 1; state = RUNNING; return 0; }
CUresult cuCheckpointProcessGetState(int pid, int *s) { logc("getstate", pid); if (fails("getstate")) return 1; *s = state; return 0; }
/* STUB_TID_SELF: the restore thread is the main thread, so a SIGSTOPped
 * process reads as stopped. */
CUresult cuCheckpointProcessGetRestoreThreadId(int pid, int *tid)
{ logc("restoretid", pid); *tid = getenv("STUB_TID_SELF") ? pid : 0; return 0; }
"""

# A rank whose library cannot quiesce ("err ..."), and whose "resume"
# works or not (argv[1] "resumes" / "stuck"), or that closes its control
# socket once it has answered "quiesce" ("vanishes": its "resume" cannot
# connect). No "hold": the tool quiesces one rank at a time, as with an
# older library.
RANK_NO_QUIESCE = r"""
import os, socket, sys, time
resumes = sys.argv[1] == "resumes"
s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
s.bind("\0nvsnap-gpushare.%d" % os.getpid())
s.listen(16)
print("ready", flush=True)
while True:
    c, _ = s.accept()
    cmd = c.recv(4096).rstrip(b"\0").decode()
    if cmd == "quiesce":
        rep = "err cannot release an IPC export"
    elif cmd == "resume":
        rep = "ok resumed" if resumes else "err state lock held"
    else:
        rep = "err unknown command"
    # "vanishes": the listening socket is gone before the tool has the
    # quiesce error, so its "resume" can only find no socket (CodeRabbit,
    # #4189, N16).
    vanish = cmd == "quiesce" and sys.argv[1] == "vanishes"
    if vanish:
        s.close()
    c.send(rep.encode() + b"\0")
    c.close()
    if vanish:
        while True:
            time.sleep(1)
"""

# Runs argv[2:] with syscall number argv[1] failing ENOSYS (seccomp);
# exits 99 if the filter cannot be installed.
NOSYS = r"""
#include <errno.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
#include <linux/filter.h>
#include <linux/seccomp.h>
#include <sys/prctl.h>
int main(int argc, char **argv)
{
    if (argc < 3) return 2;
    struct sock_filter f[] = {
        BPF_STMT(BPF_LD | BPF_W | BPF_ABS, offsetof(struct seccomp_data, nr)),
        BPF_JUMP(BPF_JMP | BPF_JEQ | BPF_K, (unsigned)atoi(argv[1]), 0, 1),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ERRNO | ENOSYS),
        BPF_STMT(BPF_RET | BPF_K, SECCOMP_RET_ALLOW),
    };
    struct sock_fprog p = { sizeof(f) / sizeof(f[0]), f };
    if (prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0) || prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &p)) {
        perror("seccomp");
        return 99;
    }
    execv(argv[2], argv + 2);
    perror("execv");
    return 2;
}
"""


# LD_PRELOAD for the tool (and its holder): while $PF_ARM exists,
# /proc/<$PF_GONE>/stat ("self": the reader's own) cannot be opened, as for
# a process that is gone, and every thread of $PF_RUNNING
# (/proc/<pid>/task/<tid>/stat) reads as running (state R), as a thread
# that does not stop (every thread of $PF_STOPPED reads as stopped, state
# T), and /proc/<$PF_SHIFT>/stat reads with a start time one tick later, as
# another process given the same pid number.
PROCFAKE = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
FILE *fopen(const char *path, const char *mode)
{
    static FILE *(*real)(const char *, const char *);
    if (!real) real = (FILE *(*)(const char *, const char *))dlsym(RTLD_NEXT, "fopen");
    const char *arm = getenv("PF_ARM"), *gone = getenv("PF_GONE"), *run = getenv("PF_RUNNING");
    char st = 'R';
    if (!run && (run = getenv("PF_STOPPED"))) st = 'T';
    if (!arm || access(arm, F_OK) != 0) return real(path, mode);
    char want[64];
    if (gone) {
        snprintf(want, sizeof(want), "/proc/%d/stat", strcmp(gone, "self") ? atoi(gone) : (int)getpid());
        if (!strcmp(path, want)) { errno = ENOENT; return NULL; }
    }
    const char *shift = getenv("PF_SHIFT");
    if (shift && snprintf(want, sizeof(want), "/proc/%d/stat", atoi(shift)) > 0 && !strcmp(path, want)) {
        FILE *f = real(path, mode);
        char *buf = f ? calloc(1, 1100) : NULL, *out = buf ? calloc(1, 1200) : NULL;  /* the FILE's for good */
        if (!out || !fgets(buf, 1024, f)) { if (f) fclose(f); free(buf); free(out); errno = ENOENT; return NULL; }
        fclose(f);
        char *t = strrchr(buf, ')'), *end;
        for (int field = 2; t && *t && field < 22; t++)  /* field 22: starttime */
            if (*t == ' ') field++;
        if (!t || !*t) { free(buf); free(out); errno = EIO; return NULL; }
        unsigned long long v = strtoull(t, &end, 10);
        snprintf(out, 1200, "%.*s%llu%s", (int)(t - buf), buf, v + 1, end);
        free(buf);
        return fmemopen(out, strlen(out), "r");
    }
    size_t pl = strlen(path);
    if (run && snprintf(want, sizeof(want), "/proc/%d/task/", atoi(run)) > 0 && !strncmp(path, want, strlen(want)) &&
        pl > 5 && !strcmp(path + pl - 5, "/stat")) {
        FILE *f = real(path, mode);
        char *buf = f ? calloc(1, 1024) : NULL;  /* the FILE's for good: a test */
        if (!buf || !fgets(buf, 1024, f)) { if (f) fclose(f); free(buf); errno = ENOENT; return NULL; }
        fclose(f);
        char *p = strrchr(buf, ')');
        if (p && p[1] == ' ' && p[2]) p[2] = st;
        return fmemopen(buf, strlen(buf), "r");
    }
    return real(path, mode);
}
"""


def start_time(pid):
    """pid's start time (/proc/PID/stat field 22, clock ticks since boot)."""
    with open("/proc/%d/stat" % pid) as f:
        return int(f.read().rsplit(")", 1)[1].split()[19])


EXIT = {("ok", None): 0, ("refused", None): 10, ("failed", "resumed"): 20, ("failed", "other"): 30}


def want_exit(outcome, source):
    if outcome == "failed":
        return EXIT[("failed", "resumed" if source == "resumed" else "other")]
    return EXIT[(outcome, None)]


# TOOL_HOOK for the tests: at the point named $HOOK_AT, write $HOOK_TEXT
# to $HOOK_FILE (a marker or a result in the tool's state directory), then
# sleep $HOOK_SLEEP_MS.
HOOK_H = r"""
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <errno.h>
#include <sys/file.h>
static int test_flock(int fd, int op)
{
    static int attempts;
    const char *limit = getenv("HOOK_FLOCK_EINTR");
    if (limit && attempts++ < atoi(limit)) {
        if (attempts > 8) _exit(92);  /* catch a nonterminating retry */
        errno = EINTR;
        return -1;
    }
    return flock(fd, op);
}
#define flock(fd, op) test_flock(fd, op)
static void test_hook_at(const char *at, int pid)
{
    const char *w = getenv("HOOK_AT"), *f = getenv("HOOK_FILE"), *t = getenv("HOOK_TEXT");
    const char *ms = getenv("HOOK_SLEEP_MS");
    (void)pid;
    if (!w || strcmp(w, at)) return;
    if (f && t) {
        FILE *o = fopen(f, "w");
        if (o) fputs(t, o), fclose(o);
    }
    if (ms) usleep((useconds_t)atoi(ms) * 1000);
    /* $HOOK_DIRIFY: that file becomes a directory with an entry, which
     * unlink cannot remove. */
    /* $HOOK_UNLINK: that file is gone (someone else removed it). */
    const char *ul = getenv("HOOK_UNLINK");
    if (ul) unlink(ul);
    const char *dz = getenv("HOOK_DIRIFY");
    if (dz) {
        char e[4096];
        unlink(dz);
        mkdir(dz, 0700);
        snprintf(e, sizeof(e), "%s/x", dz);
        FILE *o = fopen(e, "w");
        if (o) fclose(o);
    }
    /* $HOOK_SYMLINK: that file becomes a symlink (to nothing), which the
     * tool never opens and unlink removes. */
    const char *sl = getenv("HOOK_SYMLINK");
    if (sl && symlink("/nonexistent/nvsnap-test", sl) != 0) {}
}

/* Rendezvous, independent of $HOOK_AT: at $HOOK_TOUCH_AT create
 * $HOOK_TOUCH_FILE (only for pid $HOOK_TOUCH_PID, if set, and only at its
 * $HOOK_TOUCH_NTH time there, if set); at $HOOK_WAIT_AT wait (at most
 * 10 s) until $HOOK_WAIT_FILE exists. */
static void test_hook(const char *at, int pid)
{
    const char *ta = getenv("HOOK_TOUCH_AT"), *tf = getenv("HOOK_TOUCH_FILE");
    const char *tp = getenv("HOOK_TOUCH_PID"), *tn = getenv("HOOK_TOUCH_NTH");
    static int seen;  /* counted for $HOOK_TOUCH_PID only: one pid's calls do not overlap */
    if (ta && tf && !strcmp(ta, at) && (!tp || atoi(tp) == pid) && (!tn || ++seen == atoi(tn))) {
        FILE *o = fopen(tf, "w");
        if (o) fclose(o);
    }
    const char *wa = getenv("HOOK_WAIT_AT"), *wf = getenv("HOOK_WAIT_FILE");
    for (int i = 0; wa && wf && !strcmp(wa, at) && i < 1000 && access(wf, F_OK) != 0; i++) usleep(10000);
    test_hook_at(at, pid);
}

/* TOOL_HOOK_PATH: at $HOOK_PATH_AT write $HOOK_PATH_TEXT (a format, given
 * the request id: the name's hex digits) to the state directory's file
 * name (a request's reply). */
static __attribute__((unused)) void test_hook_path(const char *at, const char *name)
{
    const char *w = getenv("HOOK_PATH_AT"), *t = getenv("HOOK_PATH_TEXT");
    if (!w || !t || strcmp(w, at)) return;
    char path[4096], rid[64] = "";
    const char *dash = strchr(name, '-');
    if (dash) snprintf(rid, sizeof(rid), "%.16s", dash + 1);
    snprintf(path, sizeof(path), "%s/%s", STATE_DIR, name);
    FILE *o = fopen(path, "w");
    if (o) fprintf(o, t, rid), fclose(o);
}
"""


class ResultLine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        try:
            with open("/proc/sys/kernel/yama/ptrace_scope") as f:
                if int(f.read()) > 1:
                    raise unittest.SkipTest("Yama ptrace_scope above 1: the holder cannot freeze the fake rank")
        except OSError:
            pass
        cls.tmp = tempfile.mkdtemp()
        with open(os.path.join(cls.tmp, "stub.c"), "w") as f:
            f.write(STUB)
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(cls.tmp, "libcuda.so.1"),
                        os.path.join(cls.tmp, "stub.c")], check=True)
        cls.tool = os.path.join(cls.tmp, "nvsnap-gpu-suspend")
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, "-o", cls.tool,
                        os.path.join(SRC, "nvsnap-gpu-suspend.c"), "-ldl", "-lpthread"], check=True)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        d = tempfile.mkdtemp(dir=self.tmp)
        self.log = os.path.join(d, "rank.log")
        p = subprocess.Popen([sys.executable, "-I", "-c", RANK, self.log], stdout=subprocess.PIPE, text=True)
        if p.stdout.readline().strip() != "ready":
            p.kill()
            raise RuntimeError("fake rank did not start")
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.pid = p.pid

    def stop_rank(self):
        # Sending SIGSTOP can return before the rank has actually stopped.
        os.kill(self.pid, signal.SIGSTOP)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            event = os.waitid(os.P_PID, self.pid, os.WSTOPPED | os.WNOHANG)
            if event is not None:
                self.assertEqual(event.si_status, signal.SIGSTOP)
                return
            time.sleep(0.01)
        self.fail("fake rank did not stop")

    def good_rank(self):
        """Another fake rank like setUp's (its log beside it)."""
        p = subprocess.Popen([sys.executable, "-I", "-c", RANK, self.log + ".2"], stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline().strip(), "ready")
        return p.pid

    def other_rank(self, *argv):
        p = subprocess.Popen([sys.executable, "-I", "-c", RANK_NO_QUIESCE, *argv], stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline().strip(), "ready")
        return p.pid

    def tool_run(self, *args, fail="", state=0, env=None):
        env = {**os.environ, "LD_LIBRARY_PATH": self.tmp, "STUB_FAIL": fail, "STUB_STATE": str(state), **(env or {})}
        return subprocess.run([self.tool, *args], env=env, capture_output=True, text=True, timeout=60)

    def result(self, p, verb, outcome, source, cls=None):
        """Check p's result line and exit status; return the line's fields."""
        out = p.stdout + p.stderr
        err = [l for l in p.stderr.split("\n") if l]
        self.assertTrue(err, "no stderr at all:\n" + out)
        self.assertTrue(err[-1].startswith(PREFIX), "the last line of stderr is not the result line:\n" + out)
        self.assertEqual(sum(l.startswith(PREFIX) for l in out.split("\n")), 1, "not exactly one result line:\n" + out)
        version, _, body = err[-1][len(PREFIX):].partition(" ")
        self.assertEqual(version, "v1", out)
        fields = json.loads(body)
        self.assertEqual(sorted(fields), ["class", "outcome", "source", "verb"], out)
        self.assertEqual((fields["verb"], fields["outcome"], fields["source"]), (verb, outcome, source), out)
        if cls is not None:
            self.assertEqual(fields["class"], cls, out)
        self.assertEqual(p.returncode, want_exit(outcome, source), out)
        return fields

    def suspend(self):
        s = self.tool_run("suspend", str(self.pid))
        self.addCleanup(self.tool_run, "resume", str(self.pid))
        return s

    # ok

    def test_suspend_then_resume_through_the_holder(self):
        s = self.suspend()
        self.result(s, "suspend", "ok", "suspended", "none")
        self.result(self.tool_run("resume", str(self.pid)), "resume", "ok", "resumed", "none")

    def test_suspend_stop_then_resume(self):
        self.result(self.suspend(), "suspend", "ok", "suspended")
        self.result(self.tool_run("stop", str(self.pid)), "stop", "ok", "suspended", "none")
        self.result(self.tool_run("resume", str(self.pid), state=2), "resume", "ok", "resumed", "none")

    def test_state_reports_what_it_saw(self):
        for state, source in ((0, "resumed"), (1, "locked"), (2, "suspended")):
            self.result(self.tool_run("state", str(self.pid), state=state), "state", "ok", source, "none")

    # refused

    def test_usage_error_is_refused(self):
        # Review of #3985 (P1-b): a usage refusal touches nothing, but it
        # says where the workload is only for a verb that never leaves it
        # elsewhere; a suspend's pid may already be suspended.
        p = self.tool_run("--sync-open", "5", "suspend", str(self.pid))
        self.result(p, "suspend", "refused", "unknown", "usage")
        self.assertIn("--sync-open goes with --fabric-map", p.stderr)
        if os.path.exists(self.log):
            with open(self.log) as f:
                self.assertEqual(f.read(), "", "the rank was asked something")

    def test_usage_error_says_where_the_verb_leaves_the_workload(self):
        # Review of #3985 (P1-b): every usage refusal said "resumed", so a
        # resume refused for its options (after stop: SIGSTOPped and
        # CHECKPOINTED) told the agent the workload served.
        want = {"resume": "suspended", "open": "suspended", "stop": "suspended", "full-restore": "suspended",
                "mx-resume": "suspended", "nixl-resume": "suspended", "unlock": "unknown", "state": "unknown",
                "lock": "unknown", "mx-pause": "resumed", "nixl-pause": "resumed"}
        for verb, source in want.items():
            p = self.tool_run("--sync-open", "5", verb, str(self.pid))
            self.result(p, verb, "refused", source, "usage")
            p = self.tool_run(verb, "not-a-pid")
            self.result(p, verb, "refused", source, "usage")
            # Refused while the options are still being read.
            p = self.tool_run("--memory-vote", "x", verb, str(self.pid))
            self.result(p, verb, "refused", source, "usage")
        if os.path.exists(self.log):
            with open(self.log) as f:
                self.assertEqual(f.read(), "", "the rank was asked something")

    def test_unknown_action_is_refused(self):
        self.result(self.tool_run("frobnicate", str(self.pid)), "", "refused", "resumed", "usage")

    def test_suspend_of_a_pid_that_is_not_running_is_refused(self):
        # Review of #3985 (P1-a): the holder never read the CUDA state, so
        # a CHECKPOINTED pid (after full-save, no marker) whose quiesce
        # failed was reported failed/resumed/quiesce. Checked first now,
        # before anything is asked.
        pid = self.other_rank("resumes")
        self.result(self.tool_run("suspend", str(pid), state=2), "suspend", "refused", "suspended",
                    "already-suspended")
        self.result(self.tool_run("suspend", str(self.pid), state=1), "suspend", "refused", "locked",
                    "already-suspended")
        self.result(self.tool_run("suspend", str(self.pid), state=3), "suspend", "refused", "unknown", "cuda")
        self.result(self.tool_run("suspend", str(self.pid), fail="getstate"), "suspend", "refused", "unknown", "cuda")
        # SIGSTOPped, CUDA RUNNING, no marker (after stop): it serves nothing.
        self.stop_rank()
        try:
            p = self.tool_run("suspend", str(self.pid))
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.result(p, "suspend", "refused", "suspended", "already-suspended")
        if os.path.exists(self.log):
            with open(self.log) as f:
                self.assertEqual(f.read(), "", "the rank was asked something")

    def test_state_of_a_frozen_or_held_running_pid_is_suspended(self):
        # Review of #3985 (P2-b): CUDA RUNNING but SIGSTOPped (the restore
        # thread runs) or with a holder marker: it serves nothing.
        self.stop_rank()
        try:
            p = self.tool_run("state", str(self.pid))
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.result(p, "state", "ok", "suspended", "none")
        tool, d = self.own_state_dir_tool()
        self.stale_holder(d)
        self.result(self.run_tool(tool, "state", str(self.pid)), "state", "ok", "suspended", "none")

    def test_second_suspend_is_refused(self):
        self.result(self.suspend(), "suspend", "ok", "suspended")
        p = self.tool_run("suspend", str(self.pid))
        self.result(p, "suspend", "refused", "suspended", "already-suspended")
        self.assertIn("already suspended", p.stderr)

    def test_stop_without_a_holder_is_refused(self):
        p = self.tool_run("stop", str(self.pid))
        self.result(p, "stop", "refused", "unknown", "holder")
        self.assertIn("is not suspended", p.stderr)

    def test_a_pid_that_does_not_exist_has_exited(self):
        gone = subprocess.Popen(["true"])
        gone.wait()
        self.result(self.tool_run("suspend", str(gone.pid)), "suspend", "refused", "exited")

    # failed, source resumed

    def test_failed_lock_rolled_back(self):
        p = self.tool_run("suspend", str(self.pid), fail="lock")
        self.result(p, "suspend", "failed", "resumed", "lock")
        # The text an agent without the line reads.
        self.assertIn("suspend failed; rolled back, the workload runs as before", p.stdout + p.stderr)

    def test_failed_quiesce_resumed(self):
        pid = self.other_rank("resumes")
        p = self.tool_run("suspend", str(pid))
        self.result(p, "suspend", "failed", "resumed", "quiesce")

    # failed, source suspended (or another state that is not "resumed")

    def test_failed_quiesce_whose_resume_fails(self):
        # The rank's launches stay held: the source does not run as before.
        pid = self.other_rank("stuck")
        p = self.tool_run("suspend", str(pid))
        self.result(p, "suspend", "failed", "unknown", "quiesce")
        self.assertIn("did not resume", p.stdout + p.stderr)  # the holder logs to stdout

    def test_failed_quiesce_whose_rank_cannot_be_reached_is_unknown(self):
        # CodeRabbit (#4189, T1): a rank that answered, then could not be
        # reached by its "resume", counted as resumed (as a pid with no
        # control socket): its launches may stay held.
        pid = self.other_rank("vanishes")
        p = self.tool_run("suspend", str(pid))
        self.result(p, "suspend", "failed", "unknown", "quiesce")
        self.assertIn("did not resume", p.stdout + p.stderr)
        # Its "resume" found the socket gone, not a closed connection or a
        # timeout (CodeRabbit, #4189, N16).
        self.assertIn("pid=%d resume: err control socket gone after it answered" % pid, p.stdout + p.stderr)

    def test_lock_that_leaves_cuda_failed_is_never_resumed(self):
        # 13th review: the lock left the process's CUDA state FAILED (an
        # uncorrectable error); the rollback found nothing LOCKED or
        # CHECKPOINTED to undo and labelled the source "resumed".
        p = self.tool_run("suspend", str(self.pid), fail="lockdead")
        fields = self.result(p, "suspend", "failed", "suspended", "rollback")
        self.assertNotEqual(fields["source"], "resumed", p.stdout + p.stderr)
        self.assertIn("suspend failed and so did the rollback", p.stdout + p.stderr)

    def test_state_of_a_failed_cuda_process_is_a_failure(self):
        # 13th review: "state" printed FAILED and exited 0 with "ok".
        p = self.tool_run("state", str(self.pid), state=3)
        self.assertIn("state=FAILED", p.stdout)
        self.result(p, "state", "failed", "unknown", "cuda")

    def test_state_that_cannot_be_read_is_never_resumed(self):
        # 14th review: a "state" whose query failed reported
        # failed/resumed/error, saying the workload runs as before.
        p = self.tool_run("state", str(self.pid), fail="getstate")
        self.assertIn("get_state failed", p.stderr)
        self.result(p, "state", "failed", "unknown", "cuda")

    def test_state_of_a_stopped_pid_is_never_resumed(self):
        # 14th review: a pid left SIGSTOPped (after stop or a CRIU restore)
        # serves nothing, yet "state" reported failed/resumed/error.
        self.stop_rank()
        try:
            p = self.tool_run("state", str(self.pid), env={"STUB_TID_SELF": "1"})
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.assertIn("is SIGSTOPped", p.stderr)
        self.result(p, "state", "failed", "suspended", "state")

    def test_state_whose_cuda_cannot_load_is_never_resumed(self):
        # Review: a "state" whose CUDA checkpoint API failed to load
        # reported refused/resumed/cuda, though the pid may be stopped.
        old = tempfile.mkdtemp(dir=self.tmp)  # a driver without the checkpoint API
        with open(os.path.join(old, "stub.c"), "w") as f:
            f.write("int cuInit(unsigned f) { (void)f; return 0; }\n")
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(old, "libcuda.so.1"),
                        os.path.join(old, "stub.c")], check=True)
        self.stop_rank()
        try:
            p = self.tool_run("state", str(self.pid), env={"LD_LIBRARY_PATH": old, "STUB_TID_SELF": "1"})
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.assertIn("CUDA Checkpoint API not available", p.stderr)
        self.result(p, "state", "refused", "unknown", "cuda")

    def no_checkpoint_api(self):
        """A libcuda directory whose driver has no checkpoint API."""
        old = tempfile.mkdtemp(dir=self.tmp)
        with open(os.path.join(old, "stub.c"), "w") as f:
            f.write("int cuInit(unsigned f) { (void)f; return 0; }\n")
        subprocess.run(["gcc", "-shared", "-fPIC", "-o", os.path.join(old, "libcuda.so.1"),
                        os.path.join(old, "stub.c")], check=True)
        return old

    def test_suspend_of_a_stopped_pid_whose_cuda_cannot_load_is_unknown(self):
        # CodeRabbit (#3985, DLwZv): after "stop" the pid stays SIGSTOPped
        # and its marker is gone; a suspend whose CUDA could not load said
        # refused/resumed/cuda, so the agent kept a pod that serves nothing.
        old = self.no_checkpoint_api()
        self.stop_rank()
        try:
            p = self.tool_run("suspend", str(self.pid), env={"LD_LIBRARY_PATH": old})
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.result(p, "suspend", "refused", "unknown", "cuda")
        # Running is no proof either: CUDA state cannot be read (CodeRabbit,
        # DMzNe: a pid can be CHECKPOINTED with no marker, after full-save).
        self.result(self.tool_run("suspend", str(self.pid), env={"LD_LIBRARY_PATH": old}), "suspend", "refused",
                    "unknown", "cuda")

    def test_suspend_after_full_save_that_cannot_fork_its_holder_is_unknown(self):
        # CodeRabbit (#3985, DMzNe): full-save leaves the pid CHECKPOINTED and
        # running, with no marker; a suspend whose pipe failed said resumed.
        # fork() fails (this user's process limit), with fds to spare: the
        # pid's /proc state reads "running".
        if os.geteuid() == 0:
            self.skipTest("root is not held to RLIMIT_NPROC")
        self.result(self.tool_run("full-save", str(self.pid)), "full-save", "ok", "suspended")
        def no_fork():
            resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
        env = {**os.environ, "LD_LIBRARY_PATH": self.tmp, "STUB_FAIL": "", "STUB_STATE": "2"}
        p = subprocess.run([self.tool, "suspend", str(self.pid)], env=env, capture_output=True, text=True,
                           timeout=60, preexec_fn=no_fork)
        self.result(p, "suspend", "refused", "unknown", "internal")

    def test_suspend_of_a_stopped_pid_that_cannot_fork_its_holder_is_unknown(self):
        # CodeRabbit (#3985, DLwZw): a suspend that failed before its holder
        # (no pipe: the fd limit) said refused/resumed/internal whatever the
        # pid's state. CodeRabbit (#4189, T12): the limit leaves room for
        # the standard streams, the state directory and the run lock, but
        # not for both ends of the pipe, so the failure is the pipe's.
        def few_fds():
            resource.setrlimit(resource.RLIMIT_NOFILE, (6, 6))
        self.stop_rank()
        try:
            env = {**os.environ, "LD_LIBRARY_PATH": self.tmp, "STUB_FAIL": "", "STUB_STATE": "0"}
            p = subprocess.run([self.tool, "suspend", str(self.pid)], env=env, capture_output=True, text=True,
                               timeout=60, preexec_fn=few_fds)
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.result(p, "suspend", "refused", "unknown", "internal")
        self.assertIn("cannot create the pipe to the holder: Too many open files", p.stderr)

    def test_suspend_with_a_rejected_state_directory_is_unknown(self):
        # Review: a state directory that fails its check (mode 0755) hides
        # any holder record, so whether the pid is suspended is not known;
        # the suspend reported refused/resumed/state.
        d = os.path.join(tempfile.mkdtemp(dir=self.tmp), "sd")
        tool = os.path.join(os.path.dirname(d), "nvsnap-gpu-suspend")
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, '-DSTATE_DIR="%s"' % d,
                        "-o", tool, os.path.join(SRC, "nvsnap-gpu-suspend.c"), "-ldl", "-lpthread"], check=True)
        os.mkdir(d, 0o700)
        os.chmod(d, 0o755)
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0")
        p = subprocess.run([tool, "suspend", str(self.pid)], env=env, capture_output=True, text=True, timeout=60)
        self.assertIn("refusing to use it", p.stderr)
        self.result(p, "suspend", "refused", "unknown", "state")

    def own_state_dir_tool(self, hook=False):
        """A tool built with its own state directory (mode 0700), and it.
        hook: with TOOL_HOOK writing $HOOK_TEXT to $HOOK_FILE at $HOOK_AT."""
        d = os.path.join(tempfile.mkdtemp(dir=self.tmp), "sd")
        os.mkdir(d, 0o700)
        tool = os.path.join(os.path.dirname(d), "nvsnap-gpu-suspend")
        extra = []
        if hook:
            h = os.path.join(os.path.dirname(d), "hook.h")
            with open(h, "w") as f:
                f.write(HOOK_H)
            extra = ["-include", h, "-DTOOL_HOOK(n,p)=test_hook(n,p)", "-DTOOL_HOOK_PATH(n,p)=test_hook_path(n,p)"]
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, '-DSTATE_DIR="%s"' % d,
                        *extra, "-o", tool, os.path.join(SRC, "nvsnap-gpu-suspend.c"), "-ldl", "-lpthread"],
                       check=True)
        # Runs before setUp's cleanups: a holder a failing test leaves
        # behind traces the rank, which its parent could then never reap.
        self.addCleanup(self.kill_holders, tool, d)
        return tool, d

    def kill_holders(self, tool, d):
        for name in os.listdir(d):
            if not name.endswith(".holder"):
                continue
            try:
                with open(os.path.join(d, name)) as f:
                    pid = int(f.read().split()[0])
                with open("/proc/%d/cmdline" % pid, "rb") as f:
                    if f.read().split(b"\0")[0] == tool.encode():
                        os.kill(pid, signal.SIGKILL)
            except (OSError, ValueError, IndexError):
                pass

    def hook_run(self, tool, at, path, text, *args, state=0, sleep_ms=None):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE=str(state), HOOK_AT=at)
        if path is not None:
            env.update(HOOK_FILE=path, HOOK_TEXT=text)
        if sleep_ms is not None:
            env["HOOK_SLEEP_MS"] = str(sleep_ms)
        # Files, not pipes: a holder the run leaves behind keeps its copies
        # open, and a timeout must end the test, not wait for them.
        with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as e:
            r = subprocess.run([tool, *args], env=env, stdout=o, stderr=e, text=True, timeout=30)
            o.seek(0)
            e.seek(0)
            return subprocess.CompletedProcess(r.args, r.returncode, o.read(), e.read())

    def run_tool(self, tool, *args, state=0):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE=str(state))
        return subprocess.run([tool, *args], env=env, capture_output=True, text=True, timeout=60)

    def stale_holder(self, d, holder=None, holder_start=1, target_start=None):
        """A marker for self.pid: its holder pid (default: one that is gone)
        and start time, and the target's start time (default: self.pid's)."""
        if holder is None:
            gone = subprocess.Popen(["true"])
            gone.wait()
            holder = gone.pid
        if target_start is None:
            target_start = start_time(self.pid)
        with open(os.path.join(d, "%d.holder" % self.pid), "w") as f:
            f.write("%d %d %d 1\n" % (holder, holder_start, target_start))

    def marker(self, d):
        return os.path.exists(os.path.join(d, "%d.holder" % self.pid))

    def test_holder_marker_whose_holder_is_gone_refuses_a_suspend(self):
        # Review of #3985: a marker is removed only by its holder after a
        # completed resume, so one still there means the resume did not
        # complete (the holder may have died between full_restore and
        # remap_all), even with the pid running and CUDA RUNNING. Never
        # cleared: refused, and the marker kept.
        for state in (0, 2):  # RUNNING; CHECKPOINTED (killed while holding)
            tool, d = self.own_state_dir_tool()
            self.stale_holder(d)
            p = self.run_tool(tool, "suspend", str(self.pid), state=state)
            self.result(p, "suspend", "refused", "suspended", "already-suspended")
            self.assertTrue(self.marker(d), state)

    def test_suspend_of_any_pid_with_a_marker_is_refused(self):
        # Review of #3985 (P2-a): only pids[0]'s marker was checked.
        tool, d = self.own_state_dir_tool()
        other = self.other_rank("resumes")
        self.stale_holder(d)  # self.pid, second in the list
        p = self.run_tool(tool, "suspend", str(other), str(self.pid))
        self.result(p, "suspend", "refused", "suspended", "already-suspended")
        self.assertTrue(self.marker(d))

    def test_marker_of_an_earlier_incarnation_is_not_ours(self):
        # Review of #3985 (P2-c, invariant 2): the marker survives a
        # container restart in its /tmp; a pid of the new container with
        # the same number is another process (its start time differs), so
        # nothing of it is suspended.
        tool, d = self.own_state_dir_tool()
        self.stale_holder(d, target_start=start_time(self.pid) + 1)
        p = self.run_tool(tool, "suspend", str(self.pid))
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        self.result(p, "suspend", "ok", "suspended", "none")

    def test_resume_never_signals_a_reused_holder_pid(self):
        # Review of #3985 (P2-c): the holder is gone and its pid now names
        # another process (start time differs); kill() would signal it.
        tool, d = self.own_state_dir_tool()
        other = subprocess.Popen(["sleep", "60"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        self.stale_holder(d, holder=other.pid, holder_start=start_time(other.pid) + 1)
        p = self.run_tool(tool, "resume", str(self.pid))
        self.result(p, "resume", "failed", "unknown", "holder")
        self.assertIsNone(other.poll(), "the process at the holder's old pid was signalled")
        self.assertTrue(self.marker(d))

    def test_holder_marker_of_a_stopped_pid_stays_suspended(self):
        tool, d = self.own_state_dir_tool()
        self.stale_holder(d)
        self.stop_rank()
        try:
            p = self.run_tool(tool, "suspend", str(self.pid))
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.result(p, "suspend", "refused", "suspended", "already-suspended")
        self.assertTrue(self.marker(d))

    def test_resume_whose_holder_is_gone_is_unknown_and_keeps_the_marker(self):
        # Review of #3985 (m11): the holder is gone, so what it left the
        # pid in is not known. Before, the marker was removed, and the
        # next suspend went on as if the pid had resumed.
        tool, d = self.own_state_dir_tool()
        self.stale_holder(d)
        p = self.run_tool(tool, "resume", str(self.pid))
        self.result(p, "resume", "failed", "unknown", "holder")
        self.assertTrue(self.marker(d))
        p = self.run_tool(tool, "suspend", str(self.pid))
        self.result(p, "suspend", "refused", "suspended", "already-suspended")

    def wait_for(self, path, secs=10):
        for _ in range(secs * 100):
            if os.path.exists(path):
                return
            time.sleep(0.01)
        self.fail("%s never appeared" % path)

    def lock_free(self, d, pid):
        """Whether pid's run lock in state directory d is free now."""
        with open(os.path.join(d, "%d.lock" % pid), "a") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return False
            fcntl.flock(f, fcntl.LOCK_UN)
            return True

    def test_interrupted_run_lock_retries_are_bounded(self):
        tool, d = self.own_state_dir_tool(hook=True)
        pid = str(self.pid)
        p = self.env_run(tool, "suspend", pid, HOOK_FLOCK_EINTR="50")
        self.result(p, "suspend", "refused", "unknown", "internal")
        self.assertFalse(self.marker(d))
        self.assertTrue(self.lock_free(d, self.pid))
        self.addCleanup(self.run_tool, tool, "resume", pid)
        p = self.env_run(tool, "suspend", pid, HOOK_FLOCK_EINTR="1")
        self.result(p, "suspend", "ok", "suspended", "none")
        self.result(self.run_tool(tool, "resume", pid), "resume", "ok", "resumed", "none")

    def test_second_suspend_while_the_first_runs_is_refused(self):
        # Review of #3985 (P2): the marker is written only once a suspend
        # succeeded, so a second suspend started while the first one's
        # holder still worked found none; its failure path then unlocked
        # what the first had locked. One run per pid now (STATE_DIR/<pid>.lock).
        tool, d = self.own_state_dir_tool()
        mark = os.path.join(d, "..", "in-lock")
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", STUB_LOCK_MARK=mark)
        a = subprocess.Popen([tool, "suspend", str(self.pid)], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        try:
            self.wait_for(mark)  # the first suspend's holder is in its CUDA lock
            with open(self.log) as f:
                asked = f.read()
            for verb in ("suspend", "resume", "lock", "unlock"):
                b = self.run_tool(tool, verb, str(self.pid))
                self.result(b, verb, "refused", "unknown", "busy")
            with open(self.log) as f:
                self.assertEqual(f.read(), asked, "a refused run asked the rank something")
            self.assertFalse(self.lock_free(d, self.pid))
        finally:
            if os.path.exists(mark):
                os.unlink(mark)
        out, err = a.communicate(timeout=60)
        self.result(subprocess.CompletedProcess(a.args, a.returncode, out, err), "suspend", "ok", "suspended", "none")
        # The holder keeps the lock while it holds; a resume goes through it.
        self.assertFalse(self.lock_free(d, self.pid))
        self.result(self.run_tool(tool, "resume", str(self.pid)), "resume", "ok", "resumed", "none")
        # The holder lets the lock go before it writes its result (bounded
        # poll all the same: the holder exits just after).
        for _ in range(500):
            if self.lock_free(d, self.pid):
                break
            time.sleep(0.01)
        self.assertTrue(self.lock_free(d, self.pid))

    def test_run_lock_goes_with_a_holder_that_is_killed(self):
        # flock: released when the last process holding it exits, however.
        tool, d = self.own_state_dir_tool()
        p = self.run_tool(tool, "suspend", str(self.pid))
        self.result(p, "suspend", "ok", "suspended", "none")
        holder = int(p.stdout.split("holder pid=")[1].split()[0])
        self.assertFalse(self.lock_free(d, self.pid))
        os.kill(holder, signal.SIGKILL)
        for _ in range(500):
            if self.lock_free(d, self.pid):
                break
            time.sleep(0.01)
        self.assertTrue(self.lock_free(d, self.pid))
        os.kill(self.pid, signal.SIGCONT)  # the freeze went with the holder; the marker stays
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "refused", "suspended",
                    "already-suspended")

    def test_held_pid_refuses_every_verb_that_changes_it_as_busy(self):
        # Review of #3985 (L4a, L4c): the holder keeps the run lock for the
        # whole hold; full-save and restore are refused too, not only lock
        # and unlock.
        tool, d = self.own_state_dir_tool()
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        for verb in ("full-save", "full-restore", "lock", "checkpoint", "restore", "unlock"):
            self.result(self.run_tool(tool, verb, str(self.pid)), verb, "refused", "unknown", "busy")
        self.result(self.run_tool(tool, "resume", str(self.pid)), "resume", "ok", "resumed", "none")

    def test_marker_written_while_suspend_takes_the_lock_refuses(self):
        # Review of #3985 (L6): the markers are checked again under the run
        # lock: one written between the first check and the lock (another
        # holder's) refuses the suspend, and the rank is asked nothing.
        tool, d = self.own_state_dir_tool(hook=True)
        path = os.path.join(d, "%d.holder" % self.pid)
        p = self.hook_run(tool, "locked", path, "1 1 0\n", "suspend", str(self.pid))
        self.result(p, "suspend", "refused", "suspended", "already-suspended")
        if os.path.exists(self.log):
            with open(self.log) as f:
                self.assertEqual(f.read(), "", "the rank was asked something")

    def test_resume_never_signals_a_holder_other_than_the_one_it_checked(self):
        # CodeRabbit (#3985, DPisN): between the group's check and the
        # signal, pids[0]'s marker names another holder (here a sleeper,
        # which SIGUSR1 or SIGUSR2 would kill): refused, and it is not
        # signalled. Both resume and stop.
        tool, d = self.own_state_dir_tool(hook=True)
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        path = os.path.join(d, "%d.holder" % self.pid)
        with open(path) as f:
            mine = f.read()
        other = subprocess.Popen(["sleep", "60"])
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        # A valid record (four fields, CodeRabbit #4189, N17): the holder
        # changed, not an unreadable marker.
        text = "%d %d %d 1\n" % (other.pid, start_time(other.pid), start_time(self.pid))
        for verb in ("resume", "stop"):
            try:
                p = self.hook_run(tool, "checked", path, text, verb, str(self.pid))
            finally:
                with open(path, "w") as f:
                    f.write(mine)
            self.assertIsNone(other.poll(), "the other holder was signalled")
            self.result(p, verb, "refused", "unknown", "holder")
            self.assertIn("holder changed since its group was checked", p.stderr)
        self.result(self.run_tool(tool, "resume", str(self.pid)), "resume", "ok", "resumed", "none")

    def test_marker_that_cannot_be_removed_is_never_reported_ok(self):
        # Pass 15/16 (#3985): the holder resumed or stopped the pids, but
        # its marker stays: a later run would take a running rank for a
        # suspended one. The state is unknown, never "ok".
        tool, d = self.own_state_dir_tool(hook=True)
        marker = os.path.join(d, "%d.holder" % self.pid)
        for verb in ("resume", "stop"):
            env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", HOOK_AT="unlink",
                       HOOK_DIRIFY=marker)
            s = subprocess.run([tool, "suspend", str(self.pid)], env=env, stdout=subprocess.DEVNULL,
                               stderr=subprocess.PIPE, text=True, timeout=30)
            self.assertEqual(s.returncode, 0, s.stderr)
            try:
                p = self.run_tool(tool, verb, str(self.pid))
                # CodeRabbit (#4189, T20): a stop that leaves a marker is
                # unknown too, never a "retry": its holder is gone.
                self.result(p, verb, "failed", "unknown", "holder")
                self.assertIn("holder %s the pids, but its marker could not be removed: state unknown"
                              % ("resumed" if verb == "resume" else "stopped"), p.stderr)
            finally:
                if verb == "stop":
                    os.kill(self.pid, signal.SIGCONT)
                shutil.rmtree(marker, ignore_errors=True)
                for _ in range(100):
                    if self.lock_free(d, self.pid):
                        break
                    time.sleep(0.1)

    def test_marker_already_gone_at_resume_is_ok(self):
        # Pass 16 (#3985): a marker that is already gone when the holder
        # removes it is removed (ENOENT): the resume is ok, never unknown.
        tool, d = self.own_state_dir_tool(hook=True)
        marker = os.path.join(d, "%d.holder" % self.pid)
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", HOOK_AT="unlink",
                   HOOK_UNLINK=marker)
        s = subprocess.run([tool, "suspend", str(self.pid)], env=env, stdout=subprocess.DEVNULL,
                           stderr=subprocess.PIPE, text=True, timeout=30)
        self.assertEqual(s.returncode, 0, s.stderr)
        p = self.run_tool(tool, "resume", str(self.pid))
        self.result(p, "resume", "ok", "resumed", "none")
        self.assertFalse(self.marker(d))

    def test_earlier_processs_marker_that_cannot_be_removed_still_counts(self):
        # Pass 16 (#3985): a marker an earlier process left is removed; one
        # that cannot be removed is never taken for gone. It counts, as a
        # marker that cannot be read.
        tool, d = self.own_state_dir_tool(hook=True)
        self.stale_holder(d, target_start=start_time(self.pid) + 1)
        marker = os.path.join(d, "%d.holder" % self.pid)
        self.addCleanup(shutil.rmtree, marker, True)
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", HOOK_AT="stale",
                   HOOK_DIRIFY=marker)
        p = subprocess.run([tool, "suspend", str(self.pid)], env=env, capture_output=True, text=True, timeout=60)
        self.result(p, "suspend", "refused", "suspended", "already-suspended")
        self.assertIn("kept, as a marker that cannot be read", p.stderr)
        # "state" does not hold the run lock: it removes nothing (CodeRabbit,
        # #4189, T2), and an earlier process's marker says nothing of this one.
        shutil.rmtree(marker, True)
        self.stale_holder(d, target_start=start_time(self.pid) + 1)
        p = subprocess.run([tool, "state", str(self.pid)], env=env, capture_output=True, text=True, timeout=60)
        self.result(p, "state", "ok", "resumed", "none")
        self.assertNotIn("kept, as a marker that cannot be read", p.stderr)
        self.assertTrue(os.path.isfile(marker))

    def env_run(self, tool, *args, timeout=30, **extra):
        """tool run with extra environment (the hook's), its output in files."""
        env = {**os.environ, "LD_LIBRARY_PATH": self.tmp, "STUB_FAIL": "", "STUB_STATE": "0", **extra}
        with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as e:
            r = subprocess.run([tool, *args], env=env, stdout=o, stderr=e, text=True, timeout=timeout)
            o.seek(0)
            e.seek(0)
            return subprocess.CompletedProcess(r.args, r.returncode, o.read(), e.read())

    def test_resume_takes_only_its_own_requests_reply(self):
        # Review of #3985: a reply to another request (here a "fail") is
        # not this resume's. CodeRabbit (#4189, T13, T21): the reply names
        # the operation and the request; a reply with another request's id,
        # or another operation's (a stop's) with this one's id, is not
        # taken. The holder publishes its reply only once the caller has
        # read and passed over the other one (rendezvous), so the test
        # fails if the caller takes it.
        tool, d = self.own_state_dir_tool(hook=True)
        seen = os.path.join(d, "..", "seen")
        for text in ("fail resume 0000000000000001\n", "fail stop %s\n"):
            with self.subTest(text=text):
                if os.path.exists(seen):
                    os.unlink(seen)
                s = self.env_run(tool, "suspend", str(self.pid), HOOK_WAIT_AT="publish", HOOK_WAIT_FILE=seen)
                self.result(s, "suspend", "ok", "suspended", "none")
                self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
                p = self.env_run(tool, "resume", str(self.pid), HOOK_PATH_AT="send", HOOK_PATH_TEXT=text,
                                 HOOK_TOUCH_AT="mismatch", HOOK_TOUCH_FILE=seen)
                self.result(p, "resume", "ok", "resumed", "none")
                self.assertTrue(os.path.exists(seen), "the caller never read the other reply")
                self.assertEqual([n for n in os.listdir(d) if n.endswith(".reply") or ".reply." in n], [],
                                 "a reply was left behind")

    def test_a_reply_outlives_a_later_request_for_the_same_pid(self):
        # CodeRabbit (#4189, T8): the holder let the run lock go, then wrote
        # its resume reply; before the resume read it, a new suspend froze
        # the pid again and a stop to the new holder deleted the shared
        # result file. The resume waited out its timeout though it had
        # succeeded. Replies are per request now; each caller removes only
        # its own.
        tool, d = self.own_state_dir_tool(hook=True)
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        go = os.path.join(d, "..", "go")
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", HOOK_WAIT_AT="sent",
                   HOOK_WAIT_FILE=go)
        with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as e:
            first = subprocess.Popen([tool, "resume", str(self.pid)], env=env, stdout=o, stderr=e, text=True)
            self.addCleanup(first.wait)
            self.addCleanup(first.kill)
            try:
                for _ in range(1000):  # the first holder resumed the pid and let it go
                    if not self.marker(d) and self.lock_free(d, self.pid):
                        break
                    time.sleep(0.01)
                self.assertFalse(self.marker(d))
                self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
                try:
                    self.result(self.run_tool(tool, "stop", str(self.pid)), "stop", "ok", "suspended", "none")
                finally:
                    os.kill(self.pid, signal.SIGCONT)
            finally:
                open(go, "w").close()
            first.wait(timeout=30)
            o.seek(0)
            e.seek(0)
            self.result(subprocess.CompletedProcess(first.args, first.returncode, o.read(), e.read()), "resume", "ok",
                        "resumed", "none")

    def seccomp_launcher(self):
        """A launcher that runs argv[2:] with syscall argv[1] failing ENOSYS."""
        path = os.path.join(self.tmp, "nosys")
        if not os.path.exists(path):
            with open(path + ".c", "w") as f:
                f.write(NOSYS)
            subprocess.run(["gcc", "-O2", "-Wall", "-Werror", "-o", path, path + ".c"], check=True)
        return path

    def test_resume_and_stop_never_signal_the_holder_without_a_pidfd(self):
        # CodeRabbit (#4189, T7): the holder was signalled by pid number
        # after its start time was checked; a holder that exited meanwhile
        # left its number to another process, which got the signal. The
        # signal now goes through a pidfd opened after the check and checked
        # again. With no pidfd (pidfd_open or pidfd_send_signal missing) the
        # holder is not signalled by number instead: refused, it still holds.
        tool, d = self.own_state_dir_tool()
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        with open(os.path.join(d, "%d.holder" % self.pid)) as f:
            holder, hstart = (int(x) for x in f.read().split()[:2])
        nosys = self.seccomp_launcher()
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0")
        for nr in (434, 424):  # pidfd_open, pidfd_send_signal (the same number on every architecture)
            for verb in ("resume", "stop"):
                with self.subTest(nr=nr, verb=verb):
                    p = subprocess.run([nosys, str(nr), tool, verb, str(self.pid)], env=env, capture_output=True,
                                       text=True, timeout=60)
                    if p.returncode == 99:
                        self.skipTest("no seccomp here: " + p.stderr)
                    self.result(p, verb, "refused", "suspended", "holder")
                    self.assertIn("pidfd", p.stderr)
                    self.assertTrue(self.marker(d))
                    self.assertEqual(start_time(holder), hstart, "the holder went")
        self.result(self.run_tool(tool, "resume", str(self.pid)), "resume", "ok", "resumed", "none")

    def test_marker_that_cannot_be_published_rolls_back(self):
        # CodeRabbit (#4189, T3): the holder wrote its markers unchecked and
        # reported success; a group whose marker is missing cannot be
        # resumed or stopped. A marker that cannot be written rolls the
        # suspend back, under the run lock, and the markers written are
        # removed: "resumed" only if all of that worked.
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool(hook=True)
        bad = os.path.join(d, "%d.holder" % other)
        for how, source in (("HOOK_SYMLINK", "resumed"), ("HOOK_DIRIFY", "unknown")):
            with self.subTest(how=how):
                p = self.env_run(tool, "suspend", str(self.pid), str(other), HOOK_AT="marker", **{how: bad})
                try:
                    self.result(p, "suspend", "failed", source, "state")
                    self.assertIn("cannot publish the holder marker", p.stdout + p.stderr)
                    self.assertFalse(self.marker(d), "the marker written was left")
                    for log in (self.log, self.log + ".2"):
                        with open(log) as f:
                            cmds = [l.rstrip("\n").split(" ", 1)[1] for l in f]
                        rel = max(i for i, c in enumerate(cmds) if c.startswith("release"))
                        self.assertIn("resume", [c.split(" ")[0] for c in cmds[rel:]], cmds)
                    for _ in range(500):
                        if self.lock_free(d, self.pid) and self.lock_free(d, other):
                            break
                        time.sleep(0.01)
                    self.assertTrue(self.lock_free(d, self.pid) and self.lock_free(d, other))
                finally:
                    if os.path.isdir(bad) and not os.path.islink(bad):
                        shutil.rmtree(bad, True)
                    elif os.path.lexists(bad):
                        os.unlink(bad)

    def test_part_of_a_group_is_refused(self):
        # CodeRabbit (#4189, T4): after "suspend A B", "resume A" passed the
        # check (no other pid named) and resumed B too. A request must name
        # every pid its holder froze.
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool()
        self.result(self.run_tool(tool, "suspend", str(self.pid), str(other)), "suspend", "ok", "suspended", "none")
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid), str(other))
        for verb in ("resume", "stop"):
            for pid in (self.pid, other):
                p = self.run_tool(tool, verb, str(pid))
                self.result(p, verb, "refused", "unknown", "holder")
                self.assertIn("names 1 of the 2 pids its holder froze", p.stderr)
                self.assertTrue(self.marker(d))
        self.result(self.run_tool(tool, "resume", str(self.pid), str(other)), "resume", "ok", "resumed", "none")

    def test_interrupted_holder_lock_keeps_the_holder_available(self):
        tool, d = self.own_state_dir_tool(hook=True)
        pid = str(self.pid)
        self.addCleanup(self.run_tool, tool, "resume", pid)
        self.result(self.run_tool(tool, "suspend", pid), "suspend", "ok", "suspended", "none")
        for verb in ("resume", "stop"):
            p = self.env_run(tool, verb, pid, HOOK_FLOCK_EINTR="50")
            self.result(p, verb, "refused", "unknown", "internal")
            self.assertTrue(self.marker(d))
        p = self.env_run(tool, "resume", pid, HOOK_FLOCK_EINTR="1")
        self.result(p, "resume", "ok", "resumed", "none")
        self.assertFalse(self.marker(d))

    def test_one_signal_at_a_time_for_a_held_group(self):
        # SIGUSR1 is a standard signal. Two sends can succeed while the
        # holder receives only one request id. Exercise both sides of
        # the send, including callers naming the group in reverse order.
        other = self.good_rank()
        tool, d = self.own_state_dir_tool(hook=True)
        pids = [str(self.pid), str(other)]
        ready, send, acting, finish, duplicate = [os.path.join(d, "..", name)
                                                for name in ("ready", "send", "acting", "finish", "duplicate")]
        s = self.env_run(tool, "suspend", *pids, HOOK_TOUCH_AT="unlink", HOOK_TOUCH_FILE=acting,
                         HOOK_WAIT_AT="unlink", HOOK_WAIT_FILE=finish)
        self.result(s, "suspend", "ok", "suspended", "none")
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0",
                   HOOK_TOUCH_AT="send", HOOK_TOUCH_FILE=ready, HOOK_WAIT_AT="send", HOOK_WAIT_FILE=send)
        with subprocess.Popen([tool, "resume", *pids], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) as first:
            try:
                for phase in (ready, acting):
                    self.wait_for(phase)
                    for verb in ("resume", "stop"):
                        try:
                            second = self.env_run(tool, verb, *reversed(pids), timeout=3,
                                                  HOOK_TOUCH_AT="sent", HOOK_TOUCH_FILE=duplicate)
                        finally:
                            self.assertFalse(os.path.exists(duplicate), "a second caller signalled a busy holder")
                        self.result(second, verb, "refused", "unknown", "busy")
                    open(send, "w").close()
                open(finish, "w").close()
                out, err = first.communicate(timeout=20)
                self.result(subprocess.CompletedProcess(first.args, first.returncode, out, err), "resume",
                            "ok", "resumed", "none")
            finally:
                if first.poll() is None:
                    first.kill()
                open(finish, "w").close()
        self.assertFalse(self.marker(d))
        self.assertEqual([name for name in os.listdir(d) if ".reply" in name], [])

    def test_a_killed_caller_before_send_does_not_block_a_retry(self):
        tool, d = self.own_state_dir_tool(hook=True)
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        ready = os.path.join(d, "..", "ready")
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", HOOK_TOUCH_AT="send",
                   HOOK_TOUCH_FILE=ready, HOOK_WAIT_AT="send", HOOK_WAIT_FILE=ready + ".go")
        with subprocess.Popen([tool, "stop", str(self.pid)], env=env, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL) as first:
            try:
                self.wait_for(ready)
            finally:
                first.kill()
        self.result(self.run_tool(tool, "resume", str(self.pid)), "resume", "ok", "resumed", "none")

    def test_group_named_in_another_order_gets_its_reply(self):
        # CodeRabbit (#4189, T5): after "suspend A B", "resume B A" was
        # carried out, but the caller waited for B's result while the
        # holder wrote A's. The reply is the request's, whatever the order.
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool()
        for verb, source in (("stop", "suspended"), ("resume", "resumed")):
            with self.subTest(verb=verb):
                s = self.run_tool(tool, "suspend", str(self.pid), str(other))
                self.result(s, "suspend", "ok", "suspended", "none")
                self.addCleanup(self.run_tool, tool, "resume", str(self.pid), str(other))
                try:
                    p = self.env_run(tool, verb, str(other), str(self.pid))
                finally:
                    if verb == "stop":
                        os.kill(self.pid, signal.SIGCONT)
                        os.kill(other, signal.SIGCONT)
                self.result(p, verb, "ok", source, "none")

    def test_resume_checks_the_markers_again_under_the_run_lock(self):
        # CodeRabbit (#4189, T6): a resume that found no marker took the run
        # lock and resumed; a suspend could publish a marker between the
        # two and die. Under the lock a marker means its holder is gone:
        # failed as unknown, and the rank is asked nothing.
        tool, d = self.own_state_dir_tool(hook=True)
        gone = subprocess.Popen(["true"])
        gone.wait()
        path = os.path.join(d, "%d.holder" % self.pid)
        text = "%d 1 %d 1\n" % (gone.pid, start_time(self.pid))
        p = self.hook_run(tool, "locked", path, text, "resume", str(self.pid))
        self.result(p, "resume", "failed", "unknown", "holder")
        self.assertTrue(self.marker(d))
        if os.path.exists(self.log):
            with open(self.log) as f:
                self.assertEqual(f.read(), "", "the rank was asked something")

    def test_reads_without_the_run_lock_never_remove_a_marker(self):
        # CodeRabbit (#4189, T2): an earlier process's marker was removed by
        # path by any run, without the run lock; a holder that published
        # its own marker there meanwhile lost it. Only a run holding the
        # pid's run lock (no holder can publish then) removes one.
        tool, d = self.own_state_dir_tool()
        self.stale_holder(d, target_start=start_time(self.pid) + 1)
        self.result(self.run_tool(tool, "state", str(self.pid)), "state", "ok", "resumed", "none")
        self.assertTrue(self.marker(d))
        p = self.run_tool(tool, "stop", str(self.pid))
        self.result(p, "stop", "refused", "unknown", "holder")
        self.assertTrue(self.marker(d))
        p = self.run_tool(tool, "suspend", str(self.pid))
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        self.result(p, "suspend", "ok", "suspended", "none")
        self.assertIn("the holder marker is an earlier process's", p.stderr)

    def test_state_with_a_rejected_state_directory_is_unknown(self):
        # CodeRabbit (#4189, T9): a running pid's marker could not be looked
        # up (the state directory fails its check), and "state" said
        # resumed. A lookup that fails is unknown.
        d = os.path.join(tempfile.mkdtemp(dir=self.tmp), "sd")
        tool = os.path.join(os.path.dirname(d), "nvsnap-gpu-suspend")
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, '-DSTATE_DIR="%s"' % d,
                        "-o", tool, os.path.join(SRC, "nvsnap-gpu-suspend.c"), "-ldl", "-lpthread"], check=True)
        os.mkdir(d, 0o700)
        os.chmod(d, 0o755)
        p = self.run_tool(tool, "state", str(self.pid))
        self.assertIn("refusing to use it", p.stderr)
        self.result(p, "state", "failed", "unknown", "state")

    def test_holder_lets_the_run_lock_go_before_it_reports(self):
        # CodeRabbit (#3985, DPisO): once resume or stop has its result, the
        # pid's run lock is free, so the agent's next verb is not refused as
        # busy. The holder (it inherits the suspend's environment) sleeps
        # after its report: had it reported first, the lock would still be
        # held when the verb returns.
        tool, d = self.own_state_dir_tool(hook=True)
        for verb, source in (("resume", "resumed"), ("stop", "suspended")):
            p = self.hook_run(tool, "reported", None, None, "suspend", str(self.pid), sleep_ms=3000)
            self.result(p, "suspend", "ok", "suspended", "none")
            try:
                self.result(self.run_tool(tool, verb, str(self.pid)), verb, "ok", source)
                self.assertTrue(self.lock_free(d, self.pid), "%s returned with the run lock held" % verb)
            finally:
                if verb == "stop":
                    os.kill(self.pid, signal.SIGCONT)
            time.sleep(3.5)

    def test_a_failed_suspend_lets_the_run_lock_go_before_its_result(self):
        # Umbrella E (#4189): whatever the rollback, the run lock is released
        # before the result line is written, so a caller acting on the line
        # is never refused as busy. The hook sleeps between the two: had the
        # line come first, the lock would still be held here.
        tool, d = self.own_state_dir_tool(hook=True)
        mark = os.path.join(d, "..", "at-result")
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="lock", STUB_STATE="0", HOOK_AT="result",
                   HOOK_FILE=mark, HOOK_TEXT="x", HOOK_SLEEP_MS="3000")
        a = subprocess.Popen([tool, "suspend", str(self.pid)], env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True)
        try:
            self.wait_for(mark)
            self.assertIsNone(a.poll(), "the run ended before its result line")
            self.assertTrue(self.lock_free(d, self.pid), "the run lock was held at the result line")
        finally:
            out, err = a.communicate(timeout=30)
        self.result(subprocess.CompletedProcess(a.args, a.returncode, out, err), "suspend", "failed", "resumed",
                    "lock")

    def test_a_pid_given_twice_is_refused(self):
        # Review of #3985 (L8): one run lock and one marker per pid; a pid
        # twice would be acted on twice.
        p = self.tool_run("suspend", str(self.pid), str(self.pid))
        self.result(p, "suspend", "refused", "unknown", "usage")
        self.assertIn("is given twice", p.stderr)

    def test_run_lock_goes_with_a_holder_that_dies_before_its_report(self):
        tool, d = self.own_state_dir_tool()
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="holderdies", STUB_STATE="0")
        p = subprocess.run([tool, "suspend", str(self.pid)], env=env, capture_output=True, text=True, timeout=60)
        self.result(p, "suspend", "failed", "unknown", "holder")
        self.assertTrue(self.lock_free(d, self.pid))

    def test_marker_with_an_unknown_target_start_counts(self):
        # Review of #3985 (N1): a start time that was not known (0) proves
        # nothing, so the marker is not an earlier process's.
        tool, d = self.own_state_dir_tool()
        self.stale_holder(d, target_start=0)
        p = self.run_tool(tool, "suspend", str(self.pid))
        self.result(p, "suspend", "refused", "suspended", "already-suspended")
        self.assertTrue(self.marker(d))

    def test_marker_whose_target_start_cannot_be_read_stays(self):
        # Review of #3985 (N2): the pid's start time cannot be read (it is
        # gone): that does not prove the marker an earlier process's.
        tool, d = self.own_state_dir_tool()
        gone = subprocess.Popen(["true"])
        gone.wait()
        path = os.path.join(d, "%d.holder" % gone.pid)
        with open(path, "w") as f:
            f.write("%d 1 1\n" % gone.pid)
        self.run_tool(tool, "state", str(gone.pid))
        self.run_tool(tool, "suspend", str(gone.pid))
        self.assertTrue(os.path.exists(path))

    def test_resume_with_a_marker_on_another_pid_only_is_refused(self):
        # Review of #3985 (N10): the holder is found through the first
        # pid's marker; a marker on another pid alone is not a group this
        # run may resume, nor one it may take for unheld.
        tool, d = self.own_state_dir_tool()
        other = self.other_rank("resumes")
        self.stale_holder(d)  # self.pid, second in the list
        p = self.run_tool(tool, "resume", str(other), str(self.pid), state=2)
        self.result(p, "resume", "refused", "unknown", "holder")
        self.assertIn("not the group its holder froze", p.stderr)
        self.assertTrue(self.marker(d))
        if os.path.exists(self.log):
            with open(self.log) as f:
                self.assertEqual(f.read(), "", "the rank was asked something")

    def test_resume_of_pids_of_two_holders_is_refused(self):
        # CodeRabbit (#3985, DOSAV): only pids[0]'s holder is signalled, so
        # a resume of pids two holders froze (or one never suspended)
        # reported resumed while the other's stayed frozen.
        tool, d = self.own_state_dir_tool()
        other = self.good_rank()
        for pid in (self.pid, other):
            self.result(self.run_tool(tool, "suspend", str(pid)), "suspend", "ok", "suspended", "none")
            self.addCleanup(self.run_tool, tool, "resume", str(pid))
        p = self.run_tool(tool, "resume", str(self.pid), str(other))
        self.result(p, "resume", "refused", "unknown", "holder")
        self.assertIn("is not held by pid=%d's holder" % self.pid, p.stderr)
        self.assertTrue(self.marker(d))
        self.assertTrue(os.path.exists(os.path.join(d, "%d.holder" % other)))
        # One suspended, one never: refused too.
        third = self.other_rank("resumes")
        p = self.run_tool(tool, "resume", str(self.pid), str(third))
        self.result(p, "resume", "refused", "unknown", "holder")
        self.result(self.run_tool(tool, "resume", str(other)), "resume", "ok", "resumed", "none")
        self.result(self.run_tool(tool, "resume", str(self.pid)), "resume", "ok", "resumed", "none")

    def test_marker_names_the_holder_and_the_target_by_start_time(self):
        # Review of #3985 (N12, N13): written with a zero start time, the
        # marker proves nothing (target), or resume can never signal its
        # holder (holder).
        tool, d = self.own_state_dir_tool()
        p = self.run_tool(tool, "suspend", str(self.pid))
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        self.result(p, "suspend", "ok", "suspended", "none")
        holder = int(p.stdout.split("holder pid=")[1].split()[0])
        with open(os.path.join(d, "%d.holder" % self.pid)) as f:
            h, hs, ts, n = (int(x) for x in f.read().split())
        # n: how many pids the holder froze (CodeRabbit #4189, T4).
        self.assertEqual((h, hs, ts, n), (holder, start_time(holder), start_time(self.pid), 1))

    def test_holder_that_dies_before_its_report_is_unknown(self):
        # Review of #3985 (m2): no report from the holder leaves the pid in
        # a state no one knows; never "resumed".
        p = self.tool_run("suspend", str(self.pid), fail="holderdies")
        self.result(p, "suspend", "failed", "unknown", "holder")

    def test_failed_lock_whose_rollback_fails(self):
        p = self.tool_run("suspend", str(self.pid), fail="lock,unlock")
        self.result(p, "suspend", "failed", "suspended", "rollback")
        self.assertIn("suspend failed and so did the rollback", p.stdout + p.stderr)

    def procfake(self):
        """The PROCFAKE preload (built once)."""
        path = os.path.join(self.tmp, "libprocfake.so")
        if not os.path.exists(path):
            with open(path + ".c", "w") as f:
                f.write(PROCFAKE)
            subprocess.run(["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Werror", "-o", path, path + ".c", "-ldl"],
                           check=True)
        return path

    def test_marker_whose_identity_cannot_be_verified_rolls_back(self):
        # CodeRabbit (#4189, N3): a rank (or the holder) whose start time
        # could not be read at publication got a marker with start time 0
        # and the suspend reported success; such a marker cannot tell its
        # process from a later one with the same pid. The holder records
        # every rank's start time before it asks anything and checks it
        # again at publication: one that cannot be verified takes the
        # publication-failure path (no marker, rolled back under the run
        # locks), as a marker that cannot be written does.
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool(hook=True)
        pf = self.procfake()
        arm = os.path.join(d, "..", "arm")
        # The rank: hidden once the first marker is written (the second
        # pid's check is after it). The holder: hidden from the start (it
        # reads its own start time only to publish).
        for gone, at in ((str(other), "marker"), ("self", "locked")):
            with self.subTest(gone=gone):
                if os.path.exists(arm):
                    os.unlink(arm)
                p = self.env_run(tool, "suspend", str(self.pid), str(other), LD_PRELOAD=pf, PF_ARM=arm, PF_GONE=gone,
                                 HOOK_TOUCH_AT=at, HOOK_TOUCH_FILE=arm)
                out = p.stdout + p.stderr
                if p.returncode == 0:  # published anyway: let the next case start clean
                    self.run_tool(tool, "resume", str(self.pid), str(other))
                self.assertTrue(os.path.exists(arm), out)
                # A rank that cannot be verified is never touched again,
                # so the group cannot be told rolled back (CodeRabbit
                # #4189, P4): unknown, and only the holder's own check
                # failing leaves every rank to roll back.
                self.result(p, "suspend", "failed", "unknown" if gone != "self" else "resumed", "state")
                self.assertIn("start time cannot be verified", out)
                self.assertEqual([n for n in os.listdir(d) if n.endswith(".holder")], [], "a marker was left")
                for log in (self.log, self.log + ".2"):
                    with open(log) as f:
                        cmds = [l.rstrip("\n").split(" ", 1)[1] for l in f]
                    rel = max(i for i, c in enumerate(cmds) if c.startswith("release"))
                    rolled = "resume" in [c.split(" ")[0] for c in cmds[rel:]]
                    self.assertEqual(rolled, gone == "self" or log == self.log, (log, cmds))
                for _ in range(500):
                    if self.lock_free(d, self.pid) and self.lock_free(d, other):
                        break
                    time.sleep(0.01)
                self.assertTrue(self.lock_free(d, self.pid) and self.lock_free(d, other))
        # Verified (nothing hidden): published, each with its start time.
        if os.path.exists(arm):
            os.unlink(arm)
        p = self.env_run(tool, "suspend", str(self.pid), str(other), LD_PRELOAD=pf, PF_ARM=arm, PF_GONE=str(other))
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid), str(other))
        self.result(p, "suspend", "ok", "suspended", "none")
        for pid in (self.pid, other):
            with open(os.path.join(d, "%d.holder" % pid)) as f:
                self.assertEqual(int(f.read().split()[2]), start_time(pid))
        self.result(self.run_tool(tool, "resume", str(self.pid), str(other)), "resume", "ok", "resumed", "none")

    def test_rank_whose_start_time_changed_is_never_rolled_back(self):
        # CodeRabbit (#4189, P4): the publication check found that a rank's
        # pid now names another process (its start time changed), and the
        # rollback then sent that process the undo (remap, resume; the
        # CUDA restore and unlock). A pid that failed the check is never
        # signalled or asked anything again; the other ranks roll back,
        # and the result is unknown, never "resumed".
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool(hook=True)
        base = os.path.join(d, "..")
        arm, at, go = (os.path.join(base, n) for n in ("arm", "at", "go"))
        cuda = os.path.join(base, "cuda.log")
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", LD_PRELOAD=self.procfake(),
                   PF_ARM=arm, PF_SHIFT=str(other), HOOK_TOUCH_AT="marker", HOOK_TOUCH_FILE=at,
                   HOOK_WAIT_AT="marker", HOOK_WAIT_FILE=go, STUB_LOG=cuda)
        with tempfile.TemporaryFile("w+") as o, tempfile.TemporaryFile("w+") as e:
            sp = subprocess.Popen([tool, "suspend", str(self.pid), str(other)], env=env, stdout=o, stderr=e,
                                  text=True)
            self.addCleanup(sp.wait)
            self.addCleanup(sp.kill)
            try:
                for _ in range(1000):  # the holder is at its first marker
                    if os.path.exists(at):
                        break
                    time.sleep(0.01)
                self.assertTrue(os.path.exists(at), "the holder never reached its markers")
                with open(self.log + ".2") as f:
                    before = f.read()
                open(arm, "w").close()  # other's pid names "another process" from now on
            finally:
                open(go, "w").close()
            sp.wait(timeout=30)
            o.seek(0)
            e.seek(0)
            p = subprocess.CompletedProcess(sp.args, sp.returncode, o.read(), e.read())
        out = p.stdout + p.stderr
        # CodeRabbit (#4189, Q11): the CUDA rollback too. The verified rank
        # is restored and unlocked; no CUDA call (state query, restore,
        # unlock) names the lost rank once its pid names another process.
        calls = self.cuda_calls(cuda)
        after = [(v, pid) for v, pid, armed in calls if armed]
        self.assertIn(("restore", self.pid), after, calls)
        self.assertIn(("unlock", self.pid), after, calls)
        self.assertEqual([c for c in after if c[1] == other], [], "a CUDA call named the lost rank")
        self.result(p, "suspend", "failed", "unknown", "state")
        self.assertIn("pid=%d: its start time cannot be verified" % other, out)
        with open(self.log + ".2") as f:
            self.assertEqual(f.read(), before, "the process that failed the check was asked something")
        with open(self.log) as f:
            cmds = [l.rstrip("\n").split(" ", 1)[1] for l in f]
        rel = max(i for i, c in enumerate(cmds) if c.startswith("release"))
        self.assertIn("resume", [c.split(" ")[0] for c in cmds[rel:]], cmds)  # the verified rank rolled back
        self.assertEqual([n for n in os.listdir(d) if n.endswith(".holder")], [], "a marker was left")
        for _ in range(500):
            if self.lock_free(d, self.pid) and self.lock_free(d, other):
                break
            time.sleep(0.01)
        self.assertTrue(self.lock_free(d, self.pid) and self.lock_free(d, other))

    def cuda_calls(self, path):
        """The stub's STUB_LOG: (verb, pid, armed) per call."""
        if not os.path.exists(path):
            return []
        with open(path) as f:
            return [(v, int(p), a == "1") for v, p, a in (l.split() for l in f if l.strip())]

    def lost_rank_run(self, at, nth=None):
        """A suspend of self.pid and another rank whose pid names another
        process (PF_SHIFT) from its nth (default first) pass through the
        hook point at on: (result, the other rank, the CUDA calls)."""
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool(hook=True)
        base = os.path.join(d, "..")
        arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
        extra = dict(HOOK_TOUCH_NTH=str(nth)) if nth else {}
        p = self.env_run(tool, "suspend", str(self.pid), str(other), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(other), HOOK_TOUCH_AT=at, HOOK_TOUCH_PID=str(other), HOOK_TOUCH_FILE=arm,
                         STUB_LOG=cuda, **extra)
        if p.returncode == 0:
            self.run_tool(tool, "resume", str(self.pid), str(other))
        self.assertTrue(os.path.exists(arm), "the hook never armed:\n" + p.stdout + p.stderr)
        return p, other, self.cuda_calls(cuda)

    def test_rank_lost_during_its_stop_check_is_never_queried(self):
        # CodeRabbit (#4189, Q7): get_state checked the rank, then
        # is_stopped checked it again; a rank lost at that second check
        # read as "not stopped", and get_state asked the driver for the
        # state of the process that now has its pid. A rank lost there is
        # a failed query: no CUDA call names it again, and the suspend
        # fails, never "resumed". Its second state query is the lock's
        # (the first is the preflight's, before its identity is recorded).
        p, other, calls = self.lost_rank_run("state", nth=2)
        out = p.stdout + p.stderr
        self.assertIn("pid=%d: its start time cannot be verified" % other, out)
        self.assertEqual([c for c in calls if c[1] == other and c[2]], [], "a CUDA call named the lost rank")
        self.result(p, "suspend", "failed", "unknown")

    def test_command_never_reaches_a_rank_lost_after_its_peer_check(self):
        # CodeRabbit (#4189, Q8): ctl_rep_ms checked the rank's identity
        # before connect() and compared only the peer's pid number after
        # it; a process given that number in between got the command
        # ("hold", "release"). The identity is checked again after the
        # peer check, before send(): the lost rank is asked nothing.
        p, other, _ = self.lost_rank_run("peer")
        out = p.stdout + p.stderr
        self.assertIn("pid=%d: its start time cannot be verified" % other, out)
        with open(self.log + ".2") as f:  # a connection that sends nothing logs an empty command
            cmds = [l.rstrip("\n").split(" ", 1)[1] for l in f]
        self.assertEqual([c for c in cmds if c.strip()], [], "the lost rank was sent a command")
        self.result(p, "suspend", "failed", "unknown")

    def test_stop_never_reports_a_lost_rank_stopped(self):
        # CodeRabbit (#4189, Q10): the holder did not SIGSTOP a rank whose
        # identity it could not verify, then waited on the pid number
        # alone: a process with that number that was stopped made the stop
        # "ok" for a rank never stopped. A rank lost before or during the
        # wait is a failed stop.
        tool, d = self.own_state_dir_tool()
        arm = os.path.join(d, "..", "arm")
        s = self.env_run(tool, "suspend", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(self.pid), PF_STOPPED=str(self.pid))
        self.result(s, "suspend", "ok", "suspended", "none")
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        open(arm, "w").close()  # another process, stopped, has the rank's pid now
        try:
            p = self.run_tool(tool, "stop", str(self.pid))
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.result(p, "stop", "failed", "unknown", "holder")
        self.assertFalse(self.marker(d))

    def test_preflight_start_time_changed_during_the_state_read_is_refused(self):
        # CodeRabbit (#4189, P3): the holder read the pid's CUDA state,
        # then its start time; a pid reused between the two recorded the
        # new process's identity, unchecked. The start time is read before
        # and after the state read: if they differ the suspend is refused
        # (unknown/state), and nothing is asked of the pid.
        tool, d = self.own_state_dir_tool(hook=True)
        arm = os.path.join(d, "..", "arm")
        p = self.env_run(tool, "suspend", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(self.pid), HOOK_TOUCH_AT="preflight", HOOK_TOUCH_FILE=arm)
        out = p.stdout + p.stderr
        if p.returncode == 0:
            self.run_tool(tool, "resume", str(self.pid))
        self.assertTrue(os.path.exists(arm), out)
        self.result(p, "suspend", "refused", "unknown", "state")
        self.assertIn("pid=%d: its start time changed while its state was read" % self.pid, out)
        self.assertFalse(self.marker(d))
        if os.path.exists(self.log):
            with open(self.log) as f:
                self.assertEqual(f.read(), "", "the rank was asked something")

    def test_replies_no_caller_can_wait_for_are_removed(self):
        # CodeRabbit (#4189, N4): a reply published after its caller gave
        # up stayed for good (later requests have other ids). Each request
        # removes the replies (and reply temp files) older than an hour: a
        # caller waits at most 600 s (resume) for its reply, which is
        # written after its request. Newer ones, and other files, stay.
        tool, d = self.own_state_dir_tool()
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        now = time.time()
        files = {"req-00000000000000a1.reply": (now - 7200, False), "req-00000000000000a3.reply.tmp": (now - 7200, False),
                 "req-00000000000000a5.reply": (now - 1800, True), "req-00000000000000a7.reply": (now - 60, True),
                 "notes.reply": (now - 7200, True), "req-00000000000000a9.reply.old": (now - 7200, True)}
        for name, (t, _) in files.items():
            path = os.path.join(d, name)
            with open(path, "w") as f:
                f.write("ok resume %s\n" % name[4:20])
            os.utime(path, (t, t))
        self.result(self.run_tool(tool, "resume", str(self.pid)), "resume", "ok", "resumed", "none")
        for name, (_, kept) in files.items():
            self.assertEqual(os.path.exists(os.path.join(d, name)), kept, name)

    def test_stop_that_cannot_confirm_every_rank_stopped_is_unknown(self):
        # CodeRabbit (#4189, N5): the holder could not confirm that every
        # rank stopped; it removed the markers, replied "fail" and exited,
        # and the stop reported "suspended". No holder holds them: unknown.
        tool, d = self.own_state_dir_tool()
        arm = os.path.join(d, "..", "arm")
        s = self.env_run(tool, "suspend", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_RUNNING=str(self.pid))
        self.result(s, "suspend", "ok", "suspended", "none")
        self.addCleanup(self.run_tool, tool, "resume", str(self.pid))
        open(arm, "w").close()  # the holder now sees the rank's threads running
        try:
            p = self.run_tool(tool, "stop", str(self.pid))
        finally:
            os.kill(self.pid, signal.SIGCONT)
        self.result(p, "stop", "failed", "unknown", "holder")
        self.assertIn("holder could not tell that every pid stopped; it has exited", p.stderr)
        self.assertFalse(self.marker(d))

    def test_resume_after_stop_whose_restore_fails(self):
        self.result(self.suspend(), "suspend", "ok", "suspended")
        self.result(self.tool_run("stop", str(self.pid)), "stop", "ok", "suspended")
        p = self.tool_run("resume", str(self.pid), fail="restore", state=2)  # CHECKPOINTED, as CRIU restored it
        self.result(p, "resume", "failed", "suspended", "restore")
        self.assertIn("pids left SIGSTOPped", p.stderr)


    # A rank lost while held (review of #4189, r5): the holder's resume and
    # whatever path a resume takes report unknown, never resumed or
    # suspended.

    def test_resume_of_a_group_with_a_rank_lost_while_held_is_unknown(self):
        # A rank dies while held and its pid names another process. The
        # holder's resume can never restore it (nothing is done to a lost
        # pid), so the group is neither resumed nor still suspended as a
        # whole: unknown, and no CUDA call names the lost rank.
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool()
        base = os.path.join(d, "..")
        arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
        s = self.env_run(tool, "suspend", str(self.pid), str(other), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(other), STUB_LOG=cuda)
        self.result(s, "suspend", "ok", "suspended", "none")
        open(arm, "w").close()  # from now on the holder sees other's pid name another process
        p = self.run_tool(tool, "resume", str(self.pid), str(other))
        self.result(p, "resume", "failed", "unknown", "state")
        self.assertIn("failed its identity check", p.stderr)
        self.assertEqual([c for c in self.cuda_calls(cuda) if c[1] == other and c[2]], [],
                         "a CUDA call named the lost rank")
        # The rest stay frozen as they were: no partial restore.
        self.assertEqual([c for c in self.cuda_calls(cuda) if c[2] and c[0] in ("restore", "unlock")], [],
                         "a held rank was restored though its group cannot resume")
        # A retry finds the same: a lost pid stays lost.
        self.result(self.run_tool(tool, "resume", str(self.pid), str(other)), "resume", "failed", "unknown", "state")

    def test_marker_of_the_old_three_field_form_fails_closed(self):
        # A marker without the member count (an older holder's) cannot say
        # which group it froze: no verb takes it for resumed, and only
        # `state` may report ok (suspended); the marker stays.
        tool, d = self.own_state_dir_tool()
        with open(os.path.join(d, "%d.holder" % self.pid), "w") as f:
            f.write("%d %d %d\n" % (os.getpid(), start_time(os.getpid()), start_time(self.pid)))
        for verb in ("resume", "state", "suspend", "stop"):
            with self.subTest(verb=verb):
                p = self.run_tool(tool, verb, str(self.pid))
                if verb == "state":
                    self.result(p, "state", "ok", "suspended")
                    continue
                line = [l for l in p.stderr.splitlines() if l.startswith(PREFIX)][-1]
                self.assertNotIn('"outcome":"ok"', line)
        self.assertTrue(self.marker(d))

    # The targets are signalled only through a pidfd checked against the
    # identity recorded for them, and every CUDA call that names a pid is
    # preceded by that check (review of #4189, r5).

    def proc_state(self, pid):
        """pid's real state letter (field 3 of /proc/PID/stat)."""
        with open("/proc/%d/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()[0]

    def stopped_rank(self, tool):
        """self.pid suspended and stopped through tool: SIGSTOPped, no holder."""
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        self.addCleanup(os.kill, self.pid, signal.SIGCONT)
        self.result(self.run_tool(tool, "stop", str(self.pid)), "stop", "ok", "suspended", "none")
        self.assertEqual(self.proc_state(self.pid), "T")

    def test_stop_never_sends_sigstop_to_a_rank_whose_start_time_changed(self):
        # The holder checked the rank's identity, then sent SIGSTOP by pid
        # number: a process given that number in between was stopped. The
        # signal goes through a pidfd, checked against the recorded start
        # time just before the send; a rank that fails is not signalled and
        # the stop fails as unknown.
        tool, d = self.own_state_dir_tool(hook=True)
        arm = os.path.join(d, "..", "arm")
        s = self.env_run(tool, "suspend", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(self.pid), HOOK_TOUCH_AT="signal", HOOK_TOUCH_FILE=arm)
        self.result(s, "suspend", "ok", "suspended", "none")
        self.addCleanup(os.kill, self.pid, signal.SIGCONT)
        p = self.run_tool(tool, "stop", str(self.pid))
        self.assertNotEqual(self.proc_state(self.pid), "T", "the rank was SIGSTOPped after it failed its check")
        self.assertTrue(os.path.exists(arm), "the holder never reached the signal:\n" + p.stdout + p.stderr)
        self.result(p, "stop", "failed", "unknown", "holder")
        self.assertFalse(self.marker(d))

    def test_resume_after_stop_never_sends_sigcont_to_a_rank_whose_start_time_changed(self):
        # resume with no holder sent SIGCONT (and, on failure, SIGSTOP) by
        # pid number, with no identity at all. It records each pid's start
        # time and a pidfd when it starts; a pid that fails the check just
        # before a signal is not signalled, and the resume is unknown.
        tool, d = self.own_state_dir_tool(hook=True)
        self.stopped_rank(tool)
        base = os.path.join(d, "..")
        arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
        p = self.env_run(tool, "resume", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(self.pid), HOOK_TOUCH_AT="signal", HOOK_TOUCH_FILE=arm, STUB_STATE="2",
                         STUB_LOG=cuda)
        self.assertEqual(self.proc_state(self.pid), "T", "the rank was sent SIGCONT after it failed its check")
        self.assertTrue(os.path.exists(arm), "the resume never reached the signal:\n" + p.stdout + p.stderr)
        self.assertEqual([c for c in self.cuda_calls(cuda) if c[2]], [], "a CUDA call named the lost rank")
        self.result(p, "resume", "failed", "unknown")

    def test_resume_after_stop_never_names_a_lost_rank_to_cuda(self):
        # resume with no holder recorded no identity, so its CUDA calls
        # (state, restore, unlock) named whatever had the pid number. A pid
        # whose start time changes after the resume started is never named
        # to the driver again, and the resume is unknown.
        tool, d = self.own_state_dir_tool(hook=True)
        self.stopped_rank(tool)
        base = os.path.join(d, "..")
        arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
        p = self.env_run(tool, "resume", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(self.pid), HOOK_TOUCH_AT="state", HOOK_TOUCH_FILE=arm, STUB_STATE="2",
                         STUB_LOG=cuda)
        self.assertTrue(os.path.exists(arm), "the resume never queried the state:\n" + p.stdout + p.stderr)
        self.assertEqual([c for c in self.cuda_calls(cuda) if c[2]], [], "a CUDA call named the lost rank")
        self.result(p, "resume", "failed", "unknown")

    def test_cuda_verbs_never_name_a_lost_pid_to_cuda(self):
        # The verbs that change CUDA state directly recorded no identity
        # either. Each records the pids' start times when it starts; a pid
        # whose start time changes is never named to the driver again.
        for verb, state in (("full-restore", "2"), ("full-save", "0")):
            with self.subTest(verb=verb):
                tool, d = self.own_state_dir_tool(hook=True)
                base = os.path.join(d, "..")
                arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
                p = self.env_run(tool, verb, str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                                 PF_SHIFT=str(self.pid), HOOK_TOUCH_AT="state", HOOK_TOUCH_FILE=arm,
                                 STUB_STATE=state, STUB_LOG=cuda)
                self.assertTrue(os.path.exists(arm), "never queried the state:\n" + p.stdout + p.stderr)
                self.assertEqual([c for c in self.cuda_calls(cuda) if c[2]], [], "a CUDA call named the lost pid")
                self.result(p, verb, "failed", "unknown")

    def test_resume_after_stop_without_a_pidfd_never_signals_by_pid_number(self):
        # With no pidfd (pidfd_open or pidfd_send_signal missing) the
        # stopped pids are never sent SIGCONT by number: refused before
        # anything is done, and they stay stopped.
        tool, d = self.own_state_dir_tool()
        self.stopped_rank(tool)
        nosys = self.seccomp_launcher()
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="2")
        for nr in (434, 424):  # pidfd_open, pidfd_send_signal
            with self.subTest(nr=nr):
                p = subprocess.run([nosys, str(nr), tool, "resume", str(self.pid)], env=env, capture_output=True,
                                   text=True, timeout=60)
                if p.returncode == 99:
                    self.skipTest("no seccomp here: " + p.stderr)
                self.assertEqual(self.proc_state(self.pid), "T", "the rank was sent SIGCONT by pid number")
                self.result(p, "resume", "refused", "suspended", "internal")
                self.assertIn("pidfd", p.stderr)
        self.result(self.run_tool(tool, "resume", str(self.pid), state=2), "resume", "ok", "resumed", "none")

    def kill_nr(self):
        """kill(2)'s syscall number here."""
        import platform
        nr = {"x86_64": 62, "aarch64": 129}.get(platform.machine())
        if nr is None:
            self.skipTest("kill's syscall number is not known for " + platform.machine())
        return nr

    def test_stop_and_resume_signal_a_verified_rank_through_its_pidfd(self):
        # CodeRabbit (#4189, pass 23): the identity cases return before the
        # send, so a send by pid number at the end would pass them. With
        # kill(2) failing, a verified rank is still stopped and continued:
        # the signals go through its pidfd.
        tool, d = self.own_state_dir_tool()
        nosys = self.seccomp_launcher()
        nr = str(self.kill_nr())
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0")
        self.result(self.run_tool(tool, "suspend", str(self.pid)), "suspend", "ok", "suspended", "none")
        self.addCleanup(os.kill, self.pid, signal.SIGCONT)
        p = subprocess.run([nosys, nr, tool, "stop", str(self.pid)], env=env, capture_output=True, text=True,
                           timeout=60)
        if p.returncode == 99:
            self.skipTest("no seccomp here: " + p.stderr)
        self.result(p, "stop", "ok", "suspended", "none")
        self.assertEqual(self.proc_state(self.pid), "T", "the rank was not stopped without kill(2)")
        p = subprocess.run([nosys, nr, tool, "resume", str(self.pid)], env=dict(env, STUB_STATE="2"),
                           capture_output=True, text=True, timeout=60)
        self.result(p, "resume", "ok", "resumed", "none")
        self.assertNotEqual(self.proc_state(self.pid), "T", "the rank was not continued without kill(2)")

    def test_resume_after_stop_whose_identity_cannot_be_read_is_unknown(self):
        # CodeRabbit (#4189, pass 23): a pid whose start time cannot be read
        # (it still exists) was refused as suspended, though nothing about
        # it was checked: unknown.
        tool, d = self.own_state_dir_tool()
        self.stopped_rank(tool)
        arm = os.path.join(d, "..", "arm")
        open(arm, "w").close()
        p = self.env_run(tool, "resume", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_GONE=str(self.pid), STUB_STATE="2")
        self.result(p, "resume", "refused", "unknown", "state")
        self.assertEqual(self.proc_state(self.pid), "T")

    def test_suspend_reads_every_ranks_state_before_a_pidfd_refusal(self):
        # CodeRabbit (#4189, pass 23): the first rank's pidfd refusal said
        # "resumed" before the second rank's state was read. Every rank's
        # state comes first: one that cannot be read is unknown.
        other = self.good_rank()
        tool, d = self.own_state_dir_tool()
        arm = os.path.join(d, "..", "arm")
        open(arm, "w").close()
        nosys = self.seccomp_launcher()
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0", LD_PRELOAD=self.procfake(),
                   PF_ARM=arm, PF_GONE=str(other))
        p = subprocess.run([nosys, "424", tool, "suspend", str(self.pid), str(other)], env=env, capture_output=True,
                           text=True, timeout=60)
        if p.returncode == 99:
            self.skipTest("no seccomp here: " + p.stderr)
        self.result(p, "suspend", "refused", "unknown", "state")
        self.assertFalse(self.marker(d))

    def test_full_restore_restores_none_once_a_pid_is_lost_in_its_scan(self):
        # CodeRabbit (#4189, pass 23): full_restore restored the pids it had
        # queued before a later pid was found lost. None is restored.
        other = self.good_rank()
        tool, d = self.own_state_dir_tool(hook=True)
        base = os.path.join(d, "..")
        arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
        p = self.env_run(tool, "full-restore", str(self.pid), str(other), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(other), HOOK_TOUCH_AT="cuda-state", HOOK_TOUCH_FILE=arm, STUB_STATE="2",
                         STUB_LOG=cuda)
        self.assertTrue(os.path.exists(arm), "never queried the state:\n" + p.stdout + p.stderr)
        self.assertEqual([c for c in self.cuda_calls(cuda) if c[0] == "restore"], [],
                         "a pid was restored though another was lost")
        self.result(p, "full-restore", "failed", "unknown")

    def test_suspend_without_a_pidfd_for_its_ranks_is_refused(self):
        # A holder that cannot signal its ranks through a pidfd could only
        # stop them by pid number: the suspend is refused before anything
        # is asked of them.
        tool, d = self.own_state_dir_tool()
        nosys = self.seccomp_launcher()
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_FAIL="", STUB_STATE="0")
        for nr in (434, 424):
            with self.subTest(nr=nr):
                p = subprocess.run([nosys, str(nr), tool, "suspend", str(self.pid)], env=env, capture_output=True,
                                   text=True, timeout=60)
                if p.returncode == 99:
                    self.skipTest("no seccomp here: " + p.stderr)
                if p.returncode == 0:
                    self.run_tool(tool, "resume", str(self.pid))
                self.result(p, "suspend", "refused", "resumed", "internal")
                self.assertIn("pidfd", p.stdout + p.stderr)  # the holder's log
                self.assertFalse(self.marker(d))
                if os.path.exists(self.log):
                    with open(self.log) as f:
                        self.assertEqual(f.read(), "", "the rank was asked something")

    def test_every_driver_call_checks_the_identity_just_before(self):
        # Every CUDA driver call that names a pid (state, restore thread,
        # lock, checkpoint, restore, unlock) is preceded by the identity
        # check (pid_is_target) with nothing between: a pid whose start
        # time changes at that point (the hook just before the check) is
        # never named to the driver, and the run is unknown.
        cases = (("state", "0", "cuda-tid"), ("state", "0", "cuda-state"), ("lock", "0", "cuda-lock"),
                 ("checkpoint", "1", "cuda-checkpoint"), ("restore", "2", "cuda-restore"),
                 ("unlock", "1", "cuda-unlock"))
        for verb, state, at in cases:
            with self.subTest(verb=verb, at=at):
                tool, d = self.own_state_dir_tool(hook=True)
                base = os.path.join(d, "..")
                arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
                p = self.env_run(tool, verb, str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                                 PF_SHIFT=str(self.pid), HOOK_TOUCH_AT=at, HOOK_TOUCH_FILE=arm, STUB_STATE=state,
                                 STUB_LOG=cuda)
                self.assertEqual([c for c in self.cuda_calls(cuda) if c[2]], [], "a CUDA call named the lost pid")
                self.assertTrue(os.path.exists(arm), "never reached %s:\n%s" % (at, p.stdout + p.stderr))
                self.assertEqual(self.result(p, verb, "failed", "unknown")["outcome"], "failed")
        # The freeze's restore-thread query (resume with no holder).
        tool, d = self.own_state_dir_tool(hook=True)
        self.stopped_rank(tool)
        base = os.path.join(d, "..")
        arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
        p = self.env_run(tool, "resume", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm, PF_SHIFT=str(self.pid),
                         HOOK_TOUCH_AT="cuda-freeze-tid", HOOK_TOUCH_FILE=arm, STUB_STATE="2", STUB_LOG=cuda)
        self.assertEqual([c for c in self.cuda_calls(cuda) if c[2]], [], "a CUDA call named the lost pid")
        self.assertTrue(os.path.exists(arm), "never reached the freeze:\n" + p.stdout + p.stderr)
        self.assertEqual(self.proc_state(self.pid), "T", "the lost pid was sent SIGCONT")
        self.result(p, "resume", "failed", "unknown")

    def test_resume_whose_rank_is_lost_after_its_restore_is_unknown(self):
        # The holder restored, remapped and thawed the group, then found a
        # rank lost before it reported: the rest run, that one is not
        # known. Never "ok".
        other = self.good_rank()  # first: its cleanup runs after kill_holders
        tool, d = self.own_state_dir_tool(hook=True)
        arm = os.path.join(d, "..", "arm")
        s = self.env_run(tool, "suspend", str(self.pid), str(other), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(other), HOOK_TOUCH_AT="unlink", HOOK_TOUCH_FILE=arm)
        self.result(s, "suspend", "ok", "suspended", "none")
        p = self.run_tool(tool, "resume", str(self.pid), str(other))
        self.assertTrue(os.path.exists(arm), "the holder never reached its unlink:\n" + p.stdout + p.stderr)
        self.result(p, "resume", "failed", "unknown", "state")
        self.assertFalse(self.marker(d))

    def test_resume_after_stop_refuses_a_pid_whose_start_time_changed_at_its_pidfd_open(self):
        # The pidfd is checked against the recorded start time once open:
        # one opened on a reused number is never kept, and nothing is done.
        tool, d = self.own_state_dir_tool(hook=True)
        self.stopped_rank(tool)
        base = os.path.join(d, "..")
        arm, cuda = os.path.join(base, "arm"), os.path.join(base, "cuda.log")
        p = self.env_run(tool, "resume", str(self.pid), LD_PRELOAD=self.procfake(), PF_ARM=arm,
                         PF_SHIFT=str(self.pid), HOOK_TOUCH_AT="pidfd", HOOK_TOUCH_FILE=arm, STUB_STATE="2",
                         STUB_LOG=cuda)
        self.assertEqual(self.proc_state(self.pid), "T", "the rank was sent SIGCONT")
        self.assertEqual(self.cuda_calls(cuda), [], "a CUDA call was made")
        self.assertTrue(os.path.exists(arm), "never reached the pidfd:\n" + p.stdout + p.stderr)
        self.result(p, "resume", "refused", "unknown", "state")

if __name__ == "__main__":
    unittest.main()
