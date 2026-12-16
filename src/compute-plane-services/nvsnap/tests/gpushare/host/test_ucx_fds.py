#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No RDMA file is taken for UCX's by when it was opened.

"quiesce" refuses RDMA files a dump cannot save, except NCCL's, which
libnvsnap_ibv names by identity (nvsnap_ibv_fds, checked with kcmp) and
"release" closes. UCX's cannot be named that way: a file that appears
while UCX opens devices may be another thread's (external review
2026-12-13 pm: one opened during UCX's init was taken for UCX's, and the
release went on with it). So no list of UCX's files is kept; while UCX
contexts are held, the count refuses nothing, and release's procfs fence
decides (test_ucx_release.py, test_fence_*).

No NIC, no UCX and no root: the library is built with GPUSHARE_RDMA_DIR
naming a temporary directory whose file stands for an RDMA device. A fake
libnvsnap_ibv opens NFDS files on it, as NCCL's contexts would, and lists
them (nvsnap_ibv_fds). A stub libucp opens UCX_N files at ucp_init and
closes them at ucp_cleanup. A probe built around gpushare.c calls ucp_init
through the library and then checks the RDMA count and "quiesce". It checks
that

  * with UCX contexts held, every RDMA file but NCCL's counts (UCX's and
    another user's alike, 80 of them opened before ucp_init, or one NCCL
    closes while UCX opens its own) and "quiesce" refuses none of them;
  * after ucp_cleanup, files another user opens under UCX's old numbers
    count, and "quiesce" refuses them;
  * NCCL's files (64) are still left out, by identity.

Run: python3 -I tests/gpushare/host/test_ucx_fds.py
(CUDA_INC names the directory with cuda.h, default /usr/local/cuda/include;
UCX's headers come from the compiler's path: CPATH, or /usr/include.)
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from test_rdma_nccl import CUDA_INC, SRC, STUB  # noqa: E402

# A fake libnvsnap_ibv: at load, NFDS files open on IBDIR/uverbs0.
# shim_close_lowest closes its lowest one (NCCL closing a context).
SHIM = r"""
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
static int fds[512], n;
__attribute__((constructor)) static void init(void)
{
    char p[512];
    snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
    for (int k = getenv("NFDS") ? atoi(getenv("NFDS")) : 0; n < k && n < 512; n++)
        if ((fds[n] = open(p, O_RDWR)) < 0) exit(9);
}
void shim_close_lowest(void)
{
    if (!n) return;
    close(fds[0]);
    for (int i = 1; i < n; i++) fds[i - 1] = fds[i];
    n--;
}
int nvsnap_ibv_fence(char *r, size_t m) { snprintf(r, m, "ok"); return 0; }
int nvsnap_ibv_suspend(char *r, size_t m) { snprintf(r, m, "ok"); return 0; }
int nvsnap_ibv_restore(char *r, size_t m) { snprintf(r, m, "ok"); return 0; }
int nvsnap_ibv_map(FILE *fp) { (void)fp; return 0; }
int nvsnap_ibv_connect(const char *p, char *r, size_t m) { (void)p; snprintf(r, m, "ok"); return 0; }
void nvsnap_ibv_open(void) {}
int nvsnap_ibv_count(void) { return n > 0; }
int nvsnap_ibv_doomed(void) { return 0; }
int nvsnap_ibv_doom_if_fenced(void) { return 1; }
int nvsnap_ibv_fds(int *out, int max)
{
    for (int i = 0; i < n && i < max; i++) out[i] = fds[i];
    return n;
}
"""

# A stub libucp: ucp_init opens UCX_N files on IBDIR/uverbs0 (and, SHIFT
# set, then has NCCL close its lowest file, as another thread may meanwhile);
# ucp_cleanup closes them. stub_n counts the files it holds.
UCP = r"""
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
int stub_fds[512], stub_n;
int8_t ucp_init_version(unsigned a, unsigned b, const void *params, const void *config, void **ctx)
{
    char p[512];
    (void)a; (void)b; (void)params; (void)config;
    snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
    for (int k = getenv("UCX_N") ? atoi(getenv("UCX_N")) : 0; stub_n < k && stub_n < 512; stub_n++)
        if ((stub_fds[stub_n] = open(p, O_RDWR)) < 0) return -3;
    if (getenv("SHIFT")) {
        void *h = dlopen("libnvsnap_ibv.so", RTLD_NOW | RTLD_NOLOAD);
        void (*f)(void) = h ? (void (*)(void))dlsym(h, "shim_close_lowest") : NULL;
        if (!f) return -4;
        f();
    }
    *ctx = malloc(1);
    return 0;
}
void ucp_cleanup(void *ctx)
{
    for (int i = 0; i < stub_n; i++) close(stub_fds[i]);
    stub_n = 0;
    free(ctx);
}
"""

# argv: the shim. FOREIGN: files another user opens before ucp_init;
# CLEANUP set: ucp_cleanup, then REOPEN files another user opens after it.
# Prints the RDMA check's count and whether "quiesce" passed.
PROBE = r"""
#include "gpushare.c"

static int open_foreign(int k)
{
    char p[512];
    snprintf(p, sizeof(p), "%s/uverbs0", getenv("IBDIR"));
    for (int i = 0; i < k; i++)
        if (open(p, O_RDWR) < 0) return -1;
    return 0;
}

int main(int argc, char **argv)
{
    (void)argc;
    if (!dlopen(argv[1], RTLD_NOW | RTLD_LOCAL)) { puts(dlerror()); return 3; }
    if (open_foreign(getenv("FOREIGN") ? atoi(getenv("FOREIGN")) : 0) < 0) return 4;
    void *u = dlopen("libucp-x.so", RTLD_NOW | RTLD_LOCAL);
    if (!u) { puts(dlerror()); return 5; }
    ucp_params_t params = { .field_mask = 0 };
    ucp_context_h ctx;
    ucs_status_t s = ucp_init_version(1, 0, &params, NULL, &ctx);
    if (s != UCS_OK) { printf("init=%d\n", (int)s); return 6; }
    if (getenv("CLEANUP")) {
        ucp_cleanup(ctx);
        if (open_foreign(getenv("REOPEN") ? atoi(getenv("REOPEN")) : 0) < 0) return 7;
    }
    int *sn = dlsym(u, "stub_n");
    int o, m;
    int scanned = rdma_files(&o, &m, NULL, 1) == 0;
    printf("ucx_files=%d scanned=%d pause_open=%d ", *sn, scanned, o);
    char rep[GPUSHARE_REPLY_MAX];
    do_quiesce(rep, sizeof(rep));
    printf("quiesce_ok=%d\n", !strcmp(rep, "ok quiesced"));
    if (strcmp(rep, "ok quiesced")) fprintf(stderr, "quiesce: %s\n", rep);
    return 0;
}
"""


class UcxFds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        cls.tmp = t = tempfile.mkdtemp()
        cls.ib = os.path.join(t, "ib")
        os.mkdir(cls.ib)
        open(os.path.join(cls.ib, "uverbs0"), "w").close()

        def cc(*args):
            subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", SRC, "-I", CUDA_INC,
                            "-DGPUSHARE_RDMA_DIR=\"%s/\"" % cls.ib, *args], check=True)
        for name, text in (("stub.c", STUB), ("shim.c", SHIM), ("ucp.c", UCP), ("probe.c", PROBE)):
            with open(os.path.join(t, name), "w") as f:
                f.write(text)
        cc("-shared", "-fPIC", "-o", os.path.join(t, "libcuda.so.1"), os.path.join(t, "stub.c"))
        cc("-shared", "-fPIC", "-Wl,-soname,libnvsnap_ibv.so", "-o", os.path.join(t, "libnvsnap_ibv.so"),
           os.path.join(t, "shim.c"))
        cc("-shared", "-fPIC", "-Wl,-soname,libucp-x.so", "-o", os.path.join(t, "libucp-x.so"),
           os.path.join(t, "ucp.c"), "-ldl")
        cc("-Wno-unused-function", "-o", os.path.join(t, "probe"), os.path.join(t, "probe.c"),
           os.path.join(t, "libcuda.so.1"), "-Wl,-rpath," + t, "-ldl", "-lpthread")
        cls.env = dict(os.environ, LD_LIBRARY_PATH=t, IBDIR=cls.ib)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def probe(self, **env):
        p = subprocess.run([os.path.join(self.tmp, "probe"), os.path.join(self.tmp, "libnvsnap_ibv.so")],
                           capture_output=True, text=True, timeout=60,
                           env=dict(self.env, **{k: str(v) for k, v in env.items()}))
        self.assertEqual(p.returncode, 0, p.stdout + p.stderr)
        return dict(kv.split("=", 1) for kv in p.stdout.split())

    def test_with_ucx_held_every_file_but_nccls_counts_and_none_refuses(self):
        # 80 RDMA files another user opened, then UCX's 2: all 82 count
        # (none is UCX's by timing); "quiesce" leaves them to release's fence.
        out = self.probe(NFDS=2, FOREIGN=80, UCX_N=2)
        self.assertEqual((out["ucx_files"], out["scanned"], out["pause_open"], out["quiesce_ok"]),
                         ("2", "1", "82", "1"), out)

    def test_a_file_nccl_closes_while_ucx_opens_is_counted_and_none_refuses(self):
        out = self.probe(NFDS=64, FOREIGN=1, UCX_N=2, SHIFT=1)
        self.assertEqual((out["pause_open"], out["quiesce_ok"]), ("3", "1"), out)

    def test_after_cleanup_files_under_ucxs_old_numbers_refuse(self):
        out = self.probe(NFDS=2, UCX_N=2, CLEANUP=1, REOPEN=2)
        self.assertEqual((out["ucx_files"], out["pause_open"], out["quiesce_ok"]), ("0", "2", "0"),
                         "another user's files under UCX's old numbers were left out: %s" % out)

    def test_nccls_files_are_left_out_by_identity(self):
        out = self.probe(NFDS=64, UCX_N=2, CLEANUP=1)
        self.assertEqual((out["pause_open"], out["quiesce_ok"]), ("0", "1"), out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
