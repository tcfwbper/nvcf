#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the verbs wrapper's failure paths without a NIC or a GPU."""

import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

SRC = Path(__file__).resolve().parents[3] / "docker/agent/gpushare"
IBV = Path(os.environ.get("IBV_INC", "/usr/include"))
CUDA = Path(os.environ.get("CUDA_INC", "/usr/local/cuda/include"))

PROBE = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <dlfcn.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* Only the selected allocation fails. In particular a later attempt to
 * build the peer table would succeed even after a dropped reservation. */
static int fail;
static int fault(void) { return fail && !--fail; }
static void *grow(void *p, size_t n) { return fault() ? NULL : realloc(p, n); }
static void *zero(size_t n, size_t s) { return fault() ? NULL : calloc(n, s); }

static pthread_barrier_t together;
static int lookups, calls, absent;
static void observer(int fd, int add)
{
    assert((fd == 8 || fd == 9) && add == 1);
    __atomic_add_fetch(&calls, 1, __ATOMIC_SEQ_CST);
}
static void *lookup(void *lib, const char *name)
{
    if (strcmp(name, "nvsnap_gpushare_rdma_fd")) return dlsym(lib, name);
    __atomic_add_fetch(&lookups, 1, __ATOMIC_SEQ_CST);
    usleep(50000);  /* let a second first opener reach lookup */
    return absent ? NULL : observer;
}

#define realloc grow
#define calloc zero
#define dlsym lookup
#include "nvsnap_ibv.c"

static void *opener(void *ctx)
{
    pthread_barrier_wait(&together);
    keep_files(ctx, 1);
    return NULL;
}

static void exchange(int id)
{
    FILE *f = fopen("exchange", "w");
    assert(f);
    fprintf(f, "ibvp:%032x:1 %032x:2\nibvn:%032x:77 1\nibvq:%032x:%d:77 19\nibvk:%032x:%d 20\n",
            id, 10 + id, id, id, 5 + id, id, 50 + id);
    assert(!fclose(f));
}

/* Match the new GID alone. A dropped alias must fail this check. */
static int reserved(int id)
{
    union ibv_gid g = {0};
    g.raw[15] = 10 + id;
    struct vctx c = { .devg = &g, .n_devg = 1, .devg_gen = 1, .devg_epoch = avoid_epoch };
    return qpn_taken(&c, 5 + id) && rkey_taken(&c, 50 + id);
}

static void remap(int merge, int step)
{
    char reply[256];
    suspended = 1;
    exchange(1);
    assert(!nvsnap_ibv_connect("exchange", reply, sizeof(reply)) && reserved(1));
    unsigned epoch = avoid_epoch;
    struct rport *previous = rports;
    struct avoid_set *saved = avoid;
    exchange(2);
    suspended = !merge;
    fail = step;
    int result = nvsnap_ibv_connect("exchange", reply, sizeof(reply));
    assert(!fail && result && !strncmp(reply, "err ", 4));
    assert(avoid_epoch == epoch && saved == avoid && n_avoid == 1 && reserved(1));
    assert(previous == rports && n_rports == 1 && !reserved(2));
    uint32_t v;
    assert(!map_get(&rports[0].qpns, 6, &v) && v == 19);
    assert(!nvsnap_ibv_connect("exchange", reply, sizeof(reply)));
    assert(reserved(1) == merge && reserved(2));
    assert(!map_get(&rports[0].qpns, merge ? 6 : 7, &v) && v == 19);
}

/* Even a QP still at INIT needs every GID its peer may have seen.
 * Fail the first append, then an append after one successful entry. */
static void publish(int step)
{
    struct vgid gids[2] = {{.port = 1, .index = 3}, {.port = 1, .index = 4}};
    for (int i = 0; i < 2; i++) gids[i].cur.raw[15] = gids[i].old.raw[15] = 7 + i;
    struct vctx c = {.gids = gids, .n_gids = 2};
    struct vpd pd = {.c = &c};
    struct ibv_qp qp = {.qp_num = 22};
    struct vqp q = {.pd = &pd, .real = &qp, .v.qp_num = 11};
    struct vctx *cs[] = {&c};
    struct vqp *qs[] = {&q};
    ctxs = cs; n_ctxs = 1;
    qps = qs; n_qps = 1;
    FILE *f = tmpfile();
    assert(f);
    fail = step;
    assert(nvsnap_ibv_map(f) == -ENOMEM && !fail && ftell(f) == 0);
    /* A retry in the same process must take the lock and emit both sets. */
    assert(nvsnap_ibv_map(f) == 6);
    rewind(f);
    char line[256], prefix[64];
    for (int i = 7; i < 9; i++) {
        for (const char *p = "pni"; *p; p++) {
            snprintf(prefix, sizeof(prefix), "ibv%c:%032x:", *p, i);
            assert(fgets(line, sizeof(line), f) && !strncmp(line, prefix, strlen(prefix)));
        }
    }
    assert(!fgets(line, sizeof(line), f) && feof(f));
    assert(!fclose(f));
}

static struct ibv_qp shadow, real = {.qp_context = &shadow};
static int acked;
static int get(struct ibv_context *c, struct ibv_async_event *ev)
{
    (void)c;
    ev->event_type = IBV_EVENT_QP_FATAL;
    ev->element.qp = &real;
    return 0;
}
static void ack(struct ibv_async_event *ev) { assert(ev->element.qp == &real); acked++; }

static void exhaust(void)
{
    int p[2];
    char buf[4096] = {0};
    assert(!pipe2(p, O_NONBLOCK));
    while (write(p[1], buf, sizeof(buf)) > 0) {}
    assert(errno == EAGAIN && !fcntl(p[1], F_SETFL, 0) && dup2(p[1], 2) == 2);
    R.get_async_event = get;
    R.ack_async_event = ack;
    struct vctx c = {0};
    struct ibv_async_event ev[SPARE_UNACKED + 1];
    for (int i = 0; i <= SPARE_UNACKED; i++) {
        fail = 1;
        assert(!async_take(&c, 0, &ev[i]));
        assert(ev[i].element.qp == (i == SPARE_UNACKED ? &real : &shadow));
    }
    for (int i = SPARE_UNACKED; i >= 0; i--) ibv_ack_async_event(&ev[i]);
    assert(acked == SPARE_UNACKED + 1 && !unacked_count() && !inflight && unsupported);
    refuse_unsupported(buf, sizeof(buf));
    assert(strstr(buf, "shim_oom"));
}

int main(int argc, char **argv)
{
    alarm(4);
    if (argc == 3 && !strcmp(argv[1], "map")) publish(atoi(argv[2]));
    else if (argc == 3) remap(!strcmp(argv[1], "merge"), atoi(argv[2]));
    else if (!strcmp(argv[1], "async")) exhaust();
    else {
        absent = !strcmp(argv[1], "absent");
        pthread_t threads[8];
        struct ibv_context ctx = {.cmd_fd = 8, .async_fd = 9};
        assert(!pthread_barrier_init(&together, NULL, 8));
        for (int i = 0; i < 8; i++) assert(!pthread_create(&threads[i], NULL, opener, &ctx));
        for (int i = 0; i < 8; i++) assert(!pthread_join(threads[i], NULL));
        assert(lookups == 1 && calls == (absent ? 0 : 16));
    }
    return 0;
}
"""


class VerbsFailures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not (IBV / "infiniband/verbs.h").exists() or not (CUDA / "cuda.h").exists():
            raise unittest.SkipTest("requires gcc, IBV_INC with infiniband/verbs.h and CUDA_INC with cuda.h")
        directory = tempfile.TemporaryDirectory()
        cls.addClassCleanup(directory.cleanup)
        cls.root = Path(directory.name)
        subprocess.run(["gcc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", IBV, "-I", CUDA, "-I", SRC,
                        "-x", "c", "-", "-o", cls.root / "probe", "-ldl", "-pthread"],
                       input=PROBE, text=True, check=True)

    def probe(self, *args):
        subprocess.run(["./probe", *args], cwd=self.root, check=True, timeout=10)

    def test_reservation_failures_preserve_peer_and_reservation_tables(self):
        # Port, alias, queue-pair table and values, key table and values.
        # A merge must also copy the previous port and all its reservations.
        for mode, steps in (("publish", 6), ("merge", 12)):
            for step in range(1, steps + 1):
                with self.subTest(mode=mode, step=step):
                    self.probe(mode, str(step))

    def test_failed_gid_append_publishes_no_verbs_rows_and_allows_retry(self):
        for step in (1, 2):
            with self.subTest(step=step):
                self.probe("map", str(step))

    def test_simultaneous_first_lookups(self):
        for mode in ("present", "absent"):
            with self.subTest(mode=mode):
                self.probe(mode)

    def test_exhausted_events_with_full_stderr_can_still_be_acknowledged(self):
        self.probe("async")


if __name__ == "__main__":
    unittest.main()
