#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""UCX released at "quiesce" and made again by "resume", with a real UCX
(nvsnap_ucx.c).

No GPU and no RDMA: two UCX workers of one process talk over TCP. A plugin
linked against the system's libucp is dlopen'ed RTLD_LOCAL by a worker with
the library preloaded, as NIXL loads its UCX plugin. It checks that

  * a put through an endpoint and rkey lands before the release;
  * a "quiesce" followed by "resume" leaves UCX as it was;
  * after "quiesce", "release", "load", "remap" and "resume" the old
    endpoint fails with
    UCS_ERR_CONNECTION_RESET, and nothing crashes;
  * a new endpoint to the rebuilt worker's new address, with a new rkey of
    the same (rebuilt) memory registration, lands a put (the event fd
    is checked against the worker's own in test_ucx_release.py);
  * this holds over a second round;
  * with the map, the endpoint the app had works again, and a new endpoint
    and rkey from the address and rkey cached before the release (as NIXL
    caches its agent metadata) land a put after
    "fabmap" and "remap" with the map, and do not without it.

Run: python3 -I tests/gpushare/host/test_ucx_release_real.py
(CUDA_INC names the directory with cuda.h; UCX's headers come from the
compiler's path: CPATH, or /usr/include; UCX_LIB names the directory with
libucp.so.0, default the system's.)
"""

import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_rdma_nccl import CUDA_INC, SRC, STUB  # noqa: E402

UCX_LIB = os.environ.get("UCX_LIB", "/usr/lib/x86_64-linux-gnu" if os.uname().machine == "x86_64"
                         else "/usr/lib/aarch64-linux-gnu")

PLUGIN = r"""
#include <linux/kcmp.h>
#include <stdio.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <ucp/api/ucp.h>
static ucp_context_h ctx;
static ucp_worker_h wa, wb;
static ucp_mem_h memh;
static ucp_ep_h ep;
static ucp_rkey_h rkey;
static int efd = -1;
static char dst[64];
/* B's address and dst's packed rkey as first published: what NIXL keeps in
 * its agent metadata, built once. */
static char cached_addr[4096], cached_rkey[1024];
static size_t cached_addr_len, cached_rkey_len;

static ucs_status_t wait_req(ucs_status_ptr_t r)
{
    if (!UCS_PTR_IS_PTR(r)) return UCS_PTR_STATUS(r);
    ucs_status_t s;
    for (long i = 0; (s = ucp_request_check_status(r)) == UCS_INPROGRESS; i++) {
        if (i > 20000000) return UCS_ERR_TIMED_OUT;  /* a dead peer must not hang the test */
        ucp_worker_progress(wa), ucp_worker_progress(wb);
    }
    ucp_request_free(r);
    return s;
}

/* A new endpoint from A to the cached address, with the cached rkey. */
static ucs_status_t link_cached(void)
{
    ucp_ep_params_t p = { .field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS, .address = (ucp_address_t *)cached_addr };
    ucs_status_t s = ucp_ep_create(wa, &p, &ep);
    if (!s) s = ucp_ep_rkey_unpack(ep, cached_rkey, &rkey);
    return s;
}

static ucs_status_t cache_metadata(void)
{
    ucp_worker_attr_t a = { .field_mask = UCP_WORKER_ATTR_FIELD_ADDRESS };
    ucs_status_t s = ucp_worker_query(wb, &a);
    if (s) return s;
    memcpy(cached_addr, a.address, cached_addr_len = a.address_length);
    ucp_worker_release_address(wb, a.address);
    void *rb;
    if ((s = ucp_rkey_pack(ctx, memh, &rb, &cached_rkey_len))) return s;
    memcpy(cached_rkey, rb, cached_rkey_len);
    ucp_rkey_buffer_release(rb);
    return s;
}

/* A new endpoint from A to B's current address, and an rkey for dst. */
static ucs_status_t link_up(void)
{
    ucp_worker_attr_t a = { .field_mask = UCP_WORKER_ATTR_FIELD_ADDRESS };
    ucs_status_t s = ucp_worker_query(wb, &a);
    if (s) return s;
    ucp_ep_params_t p = { .field_mask = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS, .address = a.address };
    s = ucp_ep_create(wa, &p, &ep);
    ucp_worker_release_address(wb, a.address);
    void *rb;
    size_t rs;
    if (!s) s = ucp_rkey_pack(ctx, memh, &rb, &rs);
    if (!s) s = ucp_ep_rkey_unpack(ep, rb, &rkey), ucp_rkey_buffer_release(rb);
    return s;
}

/* Put text into dst through ep; check that it landed. */
static int put(const char *text)
{
    static char src[64];
    memset(dst, 0, sizeof(dst));
    snprintf(src, sizeof(src), "%s", text);
    ucp_request_param_t p = { .op_attr_mask = 0 };
    ucs_status_t s = wait_req(ucp_put_nbx(ep, src, strlen(src) + 1, (uint64_t)(uintptr_t)dst, rkey, &p));
    if (!s) s = wait_req(ucp_ep_flush_nbx(ep, &p));
    if (s) return s;
    return strcmp(dst, text) ? 1000 : 0;
}

int plugin(char c, char *out, size_t n)
{
    int s = 0;
    if (c == 'i') {
        ucp_params_t p = { .field_mask = UCP_PARAM_FIELD_FEATURES,
                           .features = UCP_FEATURE_RMA | UCP_FEATURE_AM | UCP_FEATURE_WAKEUP };
        ucp_config_t *cfg;
        s = ucp_config_read(NULL, NULL, &cfg);
        if (!s) s = ucp_config_modify(cfg, "TLS", "tcp"), s = s ? s : ucp_init(&p, cfg, &ctx), ucp_config_release(cfg);
        ucp_worker_params_t wp = { .field_mask = UCP_WORKER_PARAM_FIELD_THREAD_MODE, .thread_mode = UCS_THREAD_MODE_MULTI };
        if (!s) s = ucp_worker_create(ctx, &wp, &wa);
        if (!s) s = ucp_worker_create(ctx, &wp, &wb);
        if (!s) s = ucp_worker_get_efd(wa, &efd);
        ucp_mem_map_params_t mp = { .field_mask = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | UCP_MEM_MAP_PARAM_FIELD_LENGTH,
                                    .address = dst, .length = sizeof(dst) };
        if (!s) s = ucp_mem_map(ctx, &mp, &memh);
        if (!s) s = cache_metadata();
        if (!s) s = link_up();
        if (!s) s = put("hello one");
    } else if (c == 'p') s = put("stale");
    else if (c == 'n') { s = link_up(); if (!s) s = put("hello two"); }
    else if (c == 'o') { s = link_cached(); if (!s) s = put("hello cached"); }  /* from the metadata as first cached */
    else if (c == 'e') {
        int fd = -1;
        s = ucp_worker_get_efd(wa, &fd);
        if (!s) s = syscall(SYS_kcmp, getpid(), getpid(), KCMP_FILE, efd, fd) != 0;
    }
    snprintf(out, n, "%d", s);
    return s;
}
"""

WORKER = r"""
#include <dlfcn.h>
#include <stdio.h>
int main(int argc, char **argv)
{
    (void)argc;
    void *pl = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!pl) { printf("no plugin: %s\n", dlerror()); return 1; }
    int (*plugin)(char, char *, size_t) = (int (*)(char, char *, size_t))dlsym(pl, "plugin");
    printf("ready\n");
    fflush(stdout);
    char c, out[64];
    while (scanf(" %c", &c) == 1) {
        plugin(c, out, sizeof(out));
        printf("%s\n", out);
        fflush(stdout);
    }
    return 0;
}
"""


class UcxReleaseReal(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        if not os.path.exists(os.path.join(UCX_LIB, "libucp.so.0")):
            raise unittest.SkipTest("needs UCX (libucp.so.0 in UCX_LIB)")
        cls.tmp = t = tempfile.mkdtemp()
        os.chmod(t, 0o755)

        def cc(*args):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC, *args], check=True)
        for name, text in (("stub.c", STUB), ("plugin.c", PLUGIN), ("worker.c", WORKER)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c"))
        cc("-shared", "-fPIC", "-o", os.path.join(t, "plugin.so"), os.path.join(t, "plugin.c"),
           os.path.join(UCX_LIB, "libucp.so.0"), os.path.join(UCX_LIB, "libucs.so.0"))
        cc("-o", os.path.join(t, "worker"), os.path.join(t, "worker.c"), "-ldl")
        cc("-fpatchable-function-entry=4", "-shared", "-fPIC", "-o", os.path.join(t, "libnvsnap_gpushare.so"),
           os.path.join(SRC, "gpushare.c"), "-ldl", "-lpthread")
        for f in os.listdir(t):
            os.chmod(os.path.join(t, f), 0o755)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def setUp(self):
        env = dict(os.environ, LD_LIBRARY_PATH=self.tmp, LD_PRELOAD=os.path.join(self.tmp, "libnvsnap_gpushare.so"))
        self.w = subprocess.Popen([os.path.join(self.tmp, "worker"), os.path.join(self.tmp, "plugin.so")], env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.addCleanup(self.w.wait)
        self.addCleanup(self.w.kill)
        self.addCleanup(self.w.stdin.close)
        self.addCleanup(self.w.stdout.close)
        self.assertEqual(self.reply("start"), "ready")

    def reply(self, what, timeout=60):
        # One line from the worker, or the test fails (and the worker is
        # killed) after timeout s: a call that hangs is reported, not waited
        # on for good.
        box = []
        t = threading.Thread(target=lambda: box.append(self.w.stdout.readline()), daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            self.w.kill()
            t.join(5)
            self.fail("no reply from the worker to %r in %d s" % (what, timeout))
        return box[0].strip()

    def do(self, c):
        self.w.stdin.write(c + "\n")
        self.w.stdin.flush()
        return self.reply(c)

    def ctl(self, cmd):
        s = socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET)
        s.settimeout(30)
        s.connect("\0nvsnap-gpushare.%d" % self.w.pid)
        s.send(cmd.encode() + b"\0")
        rep = s.recv(4096).rstrip(b"\0").decode()
        s.close()
        return rep

    def cycle(self, rebind):
        """A suspend in place, as the tool drives it."""
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("release").startswith("ok"))
        self.assertTrue(self.ctl("load").startswith("ok"))
        m = os.path.join(self.tmp, "fab-%d" % self.w.pid)
        if rebind:
            self.assertTrue(self.ctl("fabmap " + m).endswith(", 2 UCX line(s)"))
        self.assertTrue(self.ctl("remap " + m if rebind else "remap").startswith("ok"))
        self.assertTrue(self.ctl("resume").startswith("ok"))

    def test_a_quiesce_that_goes_no_further_leaves_ucx_as_it_was(self):
        self.assertEqual(self.do("i"), "0")
        self.assertEqual(self.ctl("quiesce"), "ok quiesced")
        self.assertTrue(self.ctl("resume").startswith("ok"))
        self.assertEqual(self.do("p"), "0")  # the same endpoint lands a put

    def test_rebind_reconnects_from_cached_metadata(self):
        # The app reconnects from what it cached before the release, as NIXL
        # does: the rebind maps the old address and rkey to the new ones.
        self.assertEqual(self.do("i"), "0")
        self.cycle(rebind=True)
        self.assertEqual(self.do("p"), "0")  # the endpoint the app had works again: made to B's new address
        self.assertEqual(self.do("o"), "0")  # and a new one from the cached metadata lands a put

    def test_without_rebind_cached_metadata_does_not_reconnect(self):
        self.assertEqual(self.do("i"), "0")
        self.cycle(rebind=False)
        self.assertNotEqual(self.do("o"), "0")

    def test_release_and_rebuild_with_real_ucx(self):
        self.assertEqual(self.do("i"), "0")
        self.assertEqual(self.do("p"), "0")
        for _ in range(2):
            self.cycle(rebind=False)
            self.assertEqual(self.do("p"), "-25")  # the old endpoint: UCS_ERR_CONNECTION_RESET
            self.assertEqual(self.do("n"), "0")    # a new one lands a put
        self.assertEqual(self.w.poll(), None)


if __name__ == "__main__":
    unittest.main()
