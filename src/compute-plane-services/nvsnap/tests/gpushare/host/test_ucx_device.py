#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A process using UCX's GPU-device API is refused at "quiesce", and says why.

ucp_device_{local,remote}_mem_list_create hand GPU kernels NIC handles; no
release can take those back, so a capture must refuse while a list is live.
NIXL calls them from its UCX plugin, which it loads RTLD_LOCAL with its own
UCX copy: the library counts the lists, passes a create on to the caller's
UCX and a release to the copy that made the list.

No GPU and no UCX: two stub libucp copies (A and B) define the three calls,
a plugin linked against each is dlopen'ed RTLD_LOCAL by a worker with the
library preloaded (B first), and the test talks to the worker's control
socket. It checks that

  * with a device memory list live, "quiesce" is refused with the reason,
    and leaves the launch gates as it found them;
  * once every list is released, "quiesce" passes;
  * a create reaches the caller's own UCX copy;
  * a release reaches the copy that made the list, even when another
    copy's plugin passes it on, and only then stops counting it;
  * a create while launches are held waits for "resume", so the list it
    makes is never live through a checkpoint;
  * a create already inside UCX counts before its list exists, so a
    "quiesce" meanwhile refuses;
  * a call from outside any copy's scope with two copies loaded is not
    guessed: it fails, and nothing is counted;
  * a list made or released through a copy's own handle (dlsym) is
    counted and dropped like any other, so "quiesce" sees it, and an
    address another copy hands out again reaches that copy's release.

Run: python3 -I tests/gpushare/host/test_ucx_device.py
(CUDA_INC names the directory with cuda.h; default /usr/local/cuda/include.)
"""

import os
import select
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_rdma_nccl import CUDA_INC, SRC, STUB  # noqa: E402

# ucs_status_t is a one-byte packed enum.
# A local create stays inside UCX while the file STUB_BLOCK names exists,
# after creating the file STUB_IN names.
UCP = r"""
#include <fcntl.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>
int stub_live;  /* lists this UCX copy has handed out and not released */
int8_t ucp_device_local_mem_list_create(const void *params, void **h)
{
    const char *in = getenv("STUB_IN"), *block = getenv("STUB_BLOCK");
    (void)params;
    if (in) close(open(in, O_CREAT | O_WRONLY, 0600));
    while (block && access(block, F_OK) == 0) usleep(1000);
    *h = malloc(1);
    stub_live++;
    return 0;
}
int8_t ucp_device_remote_mem_list_create(const void *params, void **h) { (void)params; *h = malloc(1); stub_live++; return 0; }
static void release(void *h) { free(h); stub_live--; }
void ucp_device_mem_list_release(void *h) { release(h); }
/* The same release by another name, and not through the export: one this
 * library never sees (as a copy's internal table or a versioned lookup
 * would reach it). */
void stub_release(void *h) { release(h); }
"""

PLUGIN = r"""
#include <stdint.h>
int8_t ucp_device_local_mem_list_create(const void *params, void **h);
int8_t ucp_device_remote_mem_list_create(const void *params, void **h);
void ucp_device_mem_list_release(void *h);
static void *lists[2];
int plugin_create(void)
{
    int r = ucp_device_local_mem_list_create(0, &lists[0]);  /* first: a test blocks in it */
    return r | ucp_device_remote_mem_list_create(0, &lists[1]);
}
void *plugin_list(int i) { return lists[i]; }
/* A tail call: the library sees the plugin's caller. */
void plugin_release_one(void *h) { ucp_device_mem_list_release(h); }
/* Through its own UCX copy's handle (dlsym), as a plugin may. */
#include <dlfcn.h>
static void *copy(const char *lib) { return dlopen(lib, RTLD_NOW | RTLD_NOLOAD); }
void plugin_release_by_handle(const char *lib, const char *name)
{
    void (*rel)(void *) = (void (*)(void *))dlsym(copy(lib), name);
    rel(lists[0]);
    rel(lists[1]);
}
int plugin_create_by_handle(const char *lib)
{
    int8_t (*mk)(const void *, void **) = (int8_t (*)(const void *, void **))dlsym(copy(lib), "ucp_device_local_mem_list_create");
    return mk(0, &lists[0]);
}
"""

# Loads plugin B, then plugin A, RTLD_LOCAL, as NIXL loads its UCX plugin:
#   c  A creates two lists          r  A releases them
#   x  B passes A's lists on to its release
#   d  a create called from here, outside both copies' scope
#   h  A releases its lists through its copy's handle (dlsym)
#   H  the same, by a name this library never sees
#   b  B creates two lists       y  B releases them
#   k  A creates one list through its copy's handle
# Each answers with the status and both copies' live counts.
WORKER = r"""
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
int main(int argc, char **argv)
{
    (void)argc;
    void *pb = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL), *pa = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!pa || !pb) { printf("no plugin: %s\n", dlerror()); return 1; }
    int (*create)(void) = (int (*)(void))dlsym(pa, "plugin_create");
    void *(*list)(int) = (void *(*)(int))dlsym(pa, "plugin_list");
    void (*rel_a)(void *) = (void (*)(void *))dlsym(pa, "plugin_release_one");
    void (*rel_b)(void *) = (void (*)(void *))dlsym(pb, "plugin_release_one");
    int8_t (*direct)(const void *, void **) =
        (int8_t (*)(const void *, void **))dlsym(RTLD_DEFAULT, "ucp_device_local_mem_list_create");
    int (*create_b)(void) = (int (*)(void))dlsym(pb, "plugin_create");
    void *(*list_b)(int) = (void *(*)(int))dlsym(pb, "plugin_list");
    void (*by_handle)(const char *, const char *) =
        (void (*)(const char *, const char *))dlsym(pa, "plugin_release_by_handle");
    int (*mk_handle)(const char *) = (int (*)(const char *))dlsym(pa, "plugin_create_by_handle");
    void *ua = dlopen("libucp-a.so", RTLD_NOW | RTLD_NOLOAD), *ub = dlopen("libucp-b.so", RTLD_NOW | RTLD_NOLOAD);
    int *la = (int *)dlsym(ua, "stub_live"), *lb = (int *)dlsym(ub, "stub_live");
    printf("ready\n");
    fflush(stdout);
    char c;
    while (scanf(" %c", &c) == 1) {
        int r = 0;
        void *h = 0;
        if (c == 'c') r = create();
        else if (c == 'r') rel_a(list(0)), rel_a(list(1));
        else if (c == 'x') rel_b(list(0)), rel_b(list(1));
        else if (c == 'd') r = direct ? direct(0, &h) : 99;
        else if (c == 'h') by_handle("libucp-a.so", "ucp_device_mem_list_release");
        else if (c == 'H') by_handle("libucp-a.so", "stub_release");
        else if (c == 'b') r = create_b();
        else if (c == 'y') rel_b(list_b(0)), rel_b(list_b(1));
        else if (c == 'k') r = mk_handle("libucp-a.so");
        printf("r=%d a=%d b=%d\n", r, *la, *lb);
        fflush(stdout);
    }
    return 0;
}
"""

# The calling thread's current syscall, from /proc/PID/syscall: futex is
# where a create waits at the launch gate, read where the worker waits for
# its next command.
FUTEX = {"x86_64": 202, "aarch64": 98}.get(os.uname().machine)


def blocked_in_futex(pid):
    with open("/proc/%d/syscall" % pid) as f:
        return f.read().split()[0] == str(FUTEX)


REFUSED = ("err UCX's GPU-device API is in use (2 device memory list(s)): GPU kernels hold NIC handles that no "
           "release can take back")


def USED(made):
    """quiesce's refusal once the process made lists, none live: after a
    restore every create fails, so a process that makes its lists again
    would break."""
    return ("err UCX's GPU-device API was used (%d device memory list(s) made, none live): a list made again after "
            "a restore could not be (its parameters hold UCX handles this library does not map)" % made)


class UcxDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = t = tempfile.mkdtemp()

        def cc(*args):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, *args], check=True)
        for name, text in (("stub.c", STUB), ("ucp.c", UCP), ("plugin.c", PLUGIN), ("worker.c", WORKER)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c"))
        for x in ("a", "b"):
            cc("-shared", "-fPIC", "-Wl,-soname,libucp-%s.so" % x, "-o", os.path.join(t, "libucp-%s.so" % x),
               os.path.join(t, "ucp.c"))
            cc("-shared", "-fPIC", "-o", os.path.join(t, "plugin-%s.so" % x), os.path.join(t, "plugin.c"),
               "-L" + t, "-l:libucp-%s.so" % x, "-Wl,-rpath," + t)
        cc("-o", os.path.join(t, "worker"), os.path.join(t, "worker.c"), "-ldl")
        cc("-fpatchable-function-entry=4", "-shared", "-fPIC", "-o", os.path.join(t, "libnvsnap_gpushare.so"),
           os.path.join(SRC, "gpushare.c"), "-ldl", "-lpthread")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        self.block, self.entered = os.path.join(self.tmp, "block"), os.path.join(self.tmp, "in")
        for f in (self.block, self.entered):
            if os.path.exists(f):
                os.unlink(f)
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, STUB_BLOCK=self.block, STUB_IN=self.entered,
                   LD_PRELOAD=os.path.join(self.tmp, "libnvsnap_gpushare.so"))
        self.w = subprocess.Popen([os.path.join(self.tmp, "worker"), os.path.join(self.tmp, "plugin-a.so"),
                                   os.path.join(self.tmp, "plugin-b.so")], env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.w.wait)
        self.addCleanup(self.w.kill)
        self.addCleanup(self.w.stdin.close)
        self.addCleanup(self.w.stdout.close)
        self.assertEqual(self.w.stdout.readline().strip(), "ready")

    def send(self, c):
        self.w.stdin.write(c + "\n")
        self.w.stdin.flush()

    def reply(self):
        # Bounded: a create the gate never wakes fails the test.
        if not select.select([self.w.stdout], [], [], 10)[0]:
            self.fail("no reply from the worker in 10 s")
        return self.w.stdout.readline().strip()

    def worker(self, c):
        self.send(c)
        return self.reply()

    def wait_for(self, cond, what):
        for _ in range(1000):
            if cond():
                return
            time.sleep(0.01)
        self.fail("timed out waiting for " + what)

    def ctl(self, cmd):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        s.settimeout(30)
        s.connect("\0nvsnap-gpushare.%d" % self.w.pid)
        s.send(cmd.encode() + b"\0")
        rep = s.recv(4096).rstrip(b"\0").decode()
        s.close()
        return rep

    def test_a_live_device_list_refuses_quiesce(self):
        self.assertEqual(self.worker("c"), "r=0 a=2 b=0")  # the caller's own copy
        self.assertEqual(self.ctl("hold"), "ok held")
        self.assertEqual(self.ctl("quiesce"), REFUSED)
        self.assertEqual(self.ctl("poll").split()[:2], ["ok", "idle"])  # gates as "hold" left them

    def test_released_lists_still_refuse_quiesce(self):
        # Review of #4188: none live, but made once: refused (see USED).
        self.assertEqual(self.worker("c"), "r=0 a=2 b=0")
        self.assertEqual(self.worker("r"), "r=0 a=0 b=0")
        self.assertEqual(self.ctl("quiesce"), USED(2))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_release_reaches_the_copy_that_made_the_list(self):
        self.assertEqual(self.worker("c"), "r=0 a=2 b=0")
        self.assertEqual(self.worker("x"), "r=0 a=0 b=0")  # B passed A's lists on: A released them
        self.assertEqual(self.ctl("quiesce"), USED(2))  # none live: A's count went down
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_create_waits_while_launches_are_held(self):
        if FUTEX is None:
            self.skipTest("no futex syscall number for " + os.uname().machine)
        self.assertEqual(self.worker("c"), "r=0 a=2 b=0")  # starts the control socket
        self.assertEqual(self.worker("r"), "r=0 a=0 b=0")
        os.unlink(self.entered)
        self.assertEqual(self.ctl("hold"), "ok held")
        self.send("c")
        self.wait_for(lambda: blocked_in_futex(self.w.pid), "the create to wait at the launch gate")
        self.assertFalse(os.path.exists(self.entered))  # UCX not reached
        self.assertEqual(self.ctl("quiesce"), USED(2))  # the waiting create is not live
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.reply(), "r=0 a=2 b=0")  # made only after "resume"
        self.assertEqual(self.ctl("quiesce"), REFUSED)

    def test_a_create_inside_ucx_refuses_quiesce(self):
        self.assertEqual(self.worker("c"), "r=0 a=2 b=0")
        self.assertEqual(self.worker("r"), "r=0 a=0 b=0")
        os.unlink(self.entered)  # the first create's
        open(self.block, "w").close()
        self.send("c")
        self.wait_for(lambda: os.path.exists(self.entered), "the create to reach UCX")
        # Past the gate, no list yet: counted all the same.
        self.assertEqual(self.ctl("quiesce"), REFUSED.replace("(2 ", "(1 "))
        os.unlink(self.block)
        self.assertEqual(self.reply(), "r=0 a=2 b=0")
        self.assertEqual(self.worker("r"), "r=0 a=0 b=0")
        self.assertEqual(self.ctl("quiesce"), USED(4))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_list_address_reused_by_another_copy_reaches_its_own_copy(self):
        # Review of #4188: A releases its lists through its own copy's
        # handle (never seen), B's copy gets the same addresses for its
        # lists, and B's release went to A: A's count -2, B's +2.
        self.assertEqual(self.worker("c"), "r=0 a=2 b=0")
        self.assertEqual(self.worker("h"), "r=0 a=0 b=0")
        self.assertEqual(self.worker("b"), "r=0 a=0 b=2")
        self.assertEqual(self.worker("y"), "r=0 a=0 b=0", "a release reached another copy")
        self.assertEqual(self.ctl("quiesce"), USED(4))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_list_released_unseen_and_its_address_reused_is_dropped(self):
        # A release this library cannot see: the stale entry is dropped
        # when another copy hands the address out again, and B's release
        # reaches B.
        self.assertEqual(self.worker("c"), "r=0 a=2 b=0")
        self.assertEqual(self.worker("H"), "r=0 a=0 b=0")
        self.assertEqual(self.worker("b"), "r=0 a=0 b=2")
        self.assertEqual(self.worker("y"), "r=0 a=0 b=0", "a release reached another copy")
        self.assertEqual(self.ctl("quiesce"), USED(4))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_list_made_through_a_copys_handle_refuses_quiesce(self):
        # A list made through a dlsym'ed create never reached the exports:
        # "quiesce" did not see it.
        self.assertEqual(self.worker("k"), "r=0 a=1 b=0")
        self.assertEqual(self.ctl("quiesce"), REFUSED.replace("(2 ", "(1 "))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_call_outside_any_copy_is_not_guessed(self):
        # UCS_ERR_NO_ELEM; neither copy reached, nothing counted.
        self.assertEqual(self.worker("d"), "r=-12 a=0 b=0")


if __name__ == "__main__":
    unittest.main()
