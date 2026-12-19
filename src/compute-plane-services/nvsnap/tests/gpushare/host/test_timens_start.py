#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nvsnap-gpu-suspend reads every start time as the target process reads
it: in the target's time namespace.

A /proc start time (stat field 22) is shifted by the boottime offset of
the READER's time namespace. A CRIU restore puts the restored tree in a
time namespace of its own (docs/design/RESTORE-CLOCK-GPU-RELOAD.md), so
libnvsnap_gpushare, which names its own threads ("tids") with the start
times it reads there, and a tool reading from outside disagree about the
same thread: the tool froze the library's control thread (suspend), or
refused every resume after a restore ("carries libnvsnap_gpushare's name
but is not one of its threads", own_check). The tool's own records (pid
identities, markers, holders) are compared again by later runs, which the
agent may start in other namespaces, so they are read the same way.

No GPU: the fake ranks of test_sync_open run in a new time namespace with
a boottime offset of 1000 s (unshare --time --boottime), the tool outside
it, against the stub libcuda of test_result_line. The test checks:

  * a suspend, a stop and a resume after the stop (the path of a resume
    after a CRIU restore, own_check) succeed;
  * a suspend and a resume through the holder succeed for two ranks in
    one run (their start times are read from the parallel lock threads);
  * a suspend by a tool run inside the rank's time namespace and a resume
    from outside agree, and the reverse (the identity and the marker one
    run records are checked by the next, which the agent may start in
    another namespace);
  * a tool that cannot join the namespace (no CAP_SYS_ADMIN) refuses, and
    the rank is neither stopped nor traced: a start time it cannot read as
    the rank reads it is never guessed.

Creating a time namespace with offsets needs root: the test re-runs itself
with `sudo -n` when it is not root (and skips when neither works; CI fails
a skipped test). Its tools are built with state directories of their
own (-DSTATE_DIR, in the test's temporary directory, removed at the
end), so nothing root makes here reaches the tool's real state directory
or other tests.

Run: python3 -I tests/gpushare/host/test_timens_start.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_result_line  # noqa: E402  (the module, not its class: unittest would run its tests here too)
from test_sync_open import CUDA_INC, RANK, SRC  # noqa: E402

STAGE = "NVSNAP_TIMENS_TEST_STAGE"
OFFSET_S = 1000
NOBODY = 65534


def reexec():
    """Run this file again as root; None when this process already is
    that run."""
    if os.environ.get(STAGE) == "inner":
        return None
    inner = [sys.executable, "-I", os.path.abspath(__file__)]
    env = ["env", STAGE + "=inner", "CUDA_INC=" + CUDA_INC, "PATH=" + os.environ.get("PATH", "/usr/bin:/bin")]
    if os.geteuid() == 0:
        return subprocess.run(env + inner).returncode
    if shutil.which("sudo") and subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0:
        return subprocess.run(["sudo", "-n"] + env + inner).returncode
    return -1


def children(pid):
    with open("/proc/%d/task/%d/children" % (pid, pid)) as f:
        return [int(x) for x in f.read().split()]


def proc_status(pid, key):
    with open("/proc/%d/status" % pid) as f:
        for line in f:
            if line.startswith(key + ":"):
                return line.split(":", 1)[1].strip()
    return ""


def timens(pid):
    return os.readlink("/proc/%d/ns/time" % pid)


class TimeNamespaceStart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if os.geteuid() != 0 or os.environ.get(STAGE) != "inner":
            raise unittest.SkipTest("needs root (sudo -n) to make a time namespace with offsets")
        if not os.path.exists("/proc/self/ns/time"):
            raise unittest.SkipTest("the kernel has no time namespaces")
        test_result_line.ResultLine.setUpClass.__func__(cls)  # the stub libcuda, in cls.tmp
        os.chmod(cls.tmp, 0o755)
        cls.tool = cls.build_tool("state", 0)
        cls.tool_nobody = cls.build_tool("state-nobody", NOBODY)

    @classmethod
    def build_tool(cls, name, uid):
        """The tool, with a state directory of uid's own in cls.tmp."""
        d = os.path.join(cls.tmp, name)
        os.mkdir(d, 0o700)
        os.chown(d, uid, uid)
        tool = os.path.join(cls.tmp, "nvsnap-gpu-suspend-" + name)
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, '-DSTATE_DIR="%s"' % d,
                        "-o", tool, os.path.join(SRC, "nvsnap-gpu-suspend.c"), "-ldl", "-lpthread"], check=True)
        return tool

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    result = test_result_line.ResultLine.result
    tool_run = test_result_line.ResultLine.tool_run

    def rank(self, uid=None):
        """A fake rank in a new time namespace (boottime +OFFSET_S): its pid."""
        d = tempfile.mkdtemp(dir=self.tmp)
        os.chmod(d, 0o777)
        log = os.path.join(d, "rank.log")
        cmd = ["unshare", "--fork", "--time", "--boottime", str(OFFSET_S), "--"]
        if uid is not None:
            cmd += ["setpriv", "--reuid", str(uid), "--regid", str(uid), "--clear-groups",
                    "--inh-caps=-all", "--bounding-set=-all", "--"]
        p = subprocess.Popen(cmd + [sys.executable, "-I", "-c", RANK, log], stdout=subprocess.PIPE, text=True)
        self.addCleanup(p.stdout.close)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.assertEqual(p.stdout.readline().strip(), "ready")
        kids = children(p.pid)
        self.assertEqual(len(kids), 1, "unshare --fork has one child, the rank")
        pid = kids[0]
        self.addCleanup(lambda: os.kill(pid, signal.SIGKILL) if os.path.exists("/proc/%d" % pid) else None)
        # The premise: the rank's time namespace is not the tool's, and a
        # start time read inside it differs from one read here.
        self.assertNotEqual(timens(pid), timens(os.getpid()))
        with open("/proc/%d/timens_offsets" % pid) as f:
            self.assertIn("boottime %d" % OFFSET_S, " ".join(f.read().split()))
        return pid

    def stop(self, pid):
        os.kill(pid, signal.SIGSTOP)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            if proc_status(pid, "State").startswith("T"):
                return
            time.sleep(0.01)
        self.fail("fake rank %d did not stop" % pid)

    def test_suspend_stop_then_resume_in_another_time_namespace(self):
        # The resume after a CRIU restore: the rank is SIGSTOPped, its
        # library's threads are left running for their names, then checked
        # against "tids" (own_check).
        pid = self.rank()
        s = self.tool_run("suspend", str(pid))
        self.addCleanup(self.tool_run, "resume", str(pid))
        self.result(s, "suspend", "ok", "suspended")
        self.result(self.tool_run("stop", str(pid)), "stop", "ok", "suspended", "none")
        self.stop(pid)
        r = self.tool_run("resume", str(pid), state=2)
        self.result(r, "resume", "ok", "resumed", "none")
        self.assertNotIn("is not one of its threads", r.stdout + r.stderr)

    def test_two_ranks_suspend_and_resume_through_the_holder(self):
        # Asked freeze (is_own, has_keeper): the library's threads are told
        # by tid and start time. Two ranks in one run: their start times
        # are read on the parallel lock threads.
        a, b = self.rank(), self.rank()
        s = self.tool_run("suspend", str(a), str(b))
        self.addCleanup(self.tool_run, "resume", str(a), str(b))
        self.result(s, "suspend", "ok", "suspended", "none")
        self.result(self.tool_run("resume", str(a), str(b)), "resume", "ok", "resumed", "none")
        for pid in (a, b):
            self.assertEqual(proc_status(pid, "TracerPid"), "0")
            self.assertFalse(proc_status(pid, "State").startswith("T"))

    def tool_run_inside(self, pid, *args):
        """The tool, run in pid's time namespace (as the agent starts the
        resume after a restore)."""
        env = {**os.environ, "LD_LIBRARY_PATH": self.tmp, "STUB_FAIL": "", "STUB_STATE": "0"}
        return subprocess.run(["nsenter", "-t", str(pid), "-T", "--", self.tool, *args], env=env,
                              capture_output=True, text=True, timeout=60)

    def test_runs_inside_and_outside_the_namespace_agree(self):
        # The identity and the marker a run records are checked by the next
        # run, which the agent may start in another time namespace: a
        # suspend from inside the rank's namespace and a resume from
        # outside, and the reverse. Read where each run stands, the two runs
        # disagree about the rank's start time and the resume refuses.
        for inside_first in (True, False):
            pid = self.rank()
            inside = lambda *a, pid=pid: self.tool_run_inside(pid, *a)  # noqa: E731
            first, second = (inside, self.tool_run) if inside_first else (self.tool_run, inside)
            self.result(first("suspend", str(pid)), "suspend", "ok", "suspended", "none")
            res = second("resume", str(pid))
            if res.returncode:  # leave the rank running for the cleanup
                first("resume", str(pid))
            self.result(res, "resume", "ok", "resumed", "none")
            self.assertEqual(proc_status(pid, "TracerPid"), "0")
            self.assertFalse(proc_status(pid, "State").startswith("T"))

    def test_tool_that_cannot_join_refuses_and_leaves_the_rank_alone(self):
        # Unprivileged tool: it cannot join the rank's time namespace
        # (EPERM), so it cannot read the rank's start time as the rank
        # does. It refuses before touching the rank.
        pid = self.rank(uid=NOBODY)
        env = {**os.environ, "LD_LIBRARY_PATH": self.tmp, "STUB_FAIL": "", "STUB_STATE": "0"}
        p = subprocess.run(["setpriv", "--reuid", str(NOBODY), "--regid", str(NOBODY), "--clear-groups",
                            "--inh-caps=-all", "--bounding-set=-all", "--", self.tool_nobody, "suspend", str(pid)],
                           env=env, capture_output=True, text=True, timeout=60)
        last = [line for line in p.stderr.split("\n") if line][-1]
        self.assertTrue(last.startswith("nvsnap-result v1 "), p.stdout + p.stderr)
        f = json.loads(last[len("nvsnap-result v1 "):])
        self.assertEqual((f["verb"], f["outcome"]), ("suspend", "refused"), p.stdout + p.stderr)
        self.assertEqual(p.returncode, 10, p.stdout + p.stderr)
        self.assertIn("cannot be read in its time namespace", p.stdout + p.stderr)
        self.assertEqual(proc_status(pid, "TracerPid"), "0")
        self.assertFalse(proc_status(pid, "State").startswith("T"))


if __name__ == "__main__":
    rc = reexec()
    if rc is None:
        unittest.main()
    elif rc < 0:
        print("skipped: needs root (sudo -n) to make a time namespace with offsets")
        sys.exit(0)
    else:
        sys.exit(rc)
