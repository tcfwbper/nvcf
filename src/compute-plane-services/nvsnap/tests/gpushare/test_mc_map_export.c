/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * cuMemMap of a multicast object, under libnvsnap_gpushare, while another
 * thread exports the object and joins the last device. One process, two
 * GPUs, no NCCL.
 *
 * The object has 2 devices; device 0 joins, then the main thread maps the
 * object, which waits in the driver until every device has joined. A second
 * thread sleeps 1 s, exports the object as an fd
 * (cuMemExportToShareableHandle), then joins device 1. Without the shim, the
 * map returns once device 1 joins. With a shim that holds its state lock
 * across cuMemMap, the export waits for that lock, device 1 never joins, and
 * the map never returns: the test fails after 30 s. This is the deadlock of
 * NCCL's symmetric memory (below) without NCCL.
 *
 * Build: gcc -O2 -I/usr/local/cuda/include -o test_mc_map_export test_mc_map_export.c \
 *            -L/usr/local/cuda/lib64/stubs -lcuda -lpthread
 * Run:   ./test_mc_map_export                                       (control)
 *        LD_PRELOAD=.../libnvsnap_gpushare.so ./test_mc_map_export
 *        (needs 2 GPUs with multicast support, e.g. GB200 or GB300)
 * Prints PASS and exits 0 when the map returned once device 1 was being
 * added (the driver waited, and the export got through). If the map returns
 * before that, this driver does not wait and the test shows nothing: it
 * prints INCONCLUSIVE and exits 2. Prints how long the map took (about 1 s
 * when the driver waits).
 *
 * The same deadlock through NCCL (2.31 or later; 4 GPUs on one node):
 * mpirun -np 4, each rank ncclCommInitRank, ncclMemAlloc(3 MiB), then
 * ncclCommWindowRegister(comm, buf, 3 MiB, &win, NCCL_WIN_COLL_SYMMETRIC);
 * ranks other than 0 sleep 2 s before the register, so that rank 0 maps the
 * multicast object (symTeamObtain, cuMemMap) before any peer asks rank 0's
 * proxy thread for the object's fd (ncclNvlsGroupConnect, proxyGetFd,
 * cuMemExportToShareableHandle). Under LD_PRELOAD=libnvsnap_gpushare.so with
 * the lock held across cuMemMap, the register never returns: rank 0 polls in
 * cuMemMap, its proxy thread waits in the shim's export, and the other ranks
 * wait in ncclProxyClientGetFdBlocking. Without the shim, or with the fix,
 * it returns. nccl-tests all_reduce_perf -R 2 on 4 GPUs takes the same path
 * but hits the race only some of the time.
 */
#include <cuda.h>
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#define CK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { \
    const char *s_ = "?"; cuGetErrorName(r_, &s_); \
    fprintf(stderr, "FAIL: %s: %s\n", #x, s_); exit(1); } } while (0)

static CUmemGenericAllocationHandle mc;
static CUcontext ctx1;
static CUdevice dev1;

static double now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

static void on_alarm(int s)
{
    static const char m[] = "FAIL: the map of the multicast object, or the late peer's export and join, did not finish in 30 s (deadlock)\n";
    ssize_t __attribute__((unused)) w = write(2, m, sizeof(m) - 1);
    (void)s;
    _exit(1);
}

/* The late peer: export the object (as NCCL's proxy thread does for it),
 * then join the last device. */
static int joining;  /* device 1 is being added (set just before the call) */

static void *late_peer(void *a)
{
    (void)a;
    sleep(1);
    CK(cuCtxSetCurrent(ctx1));
    int fd = -1;
    CK(cuMemExportToShareableHandle(&fd, mc, CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR, 0));
    printf("exported fd %d\n", fd);
    __atomic_store_n(&joining, 1, __ATOMIC_SEQ_CST);
    CK(cuMulticastAddDevice(mc, dev1));
    printf("device 1 joined\n");
    close(fd);
    return NULL;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    CK(cuInit(0));
    int n = 0, mc0 = 0, mc1 = 0;
    CK(cuDeviceGetCount(&n));
    if (n < 2) { fprintf(stderr, "FAIL: needs 2 GPUs, found %d\n", n); return 1; }
    CUdevice dev0;
    CUcontext ctx0;
    CK(cuDeviceGet(&dev0, 0));
    CK(cuDeviceGet(&dev1, 1));
    CK(cuDeviceGetAttribute(&mc0, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev0));
    CK(cuDeviceGetAttribute(&mc1, CU_DEVICE_ATTRIBUTE_MULTICAST_SUPPORTED, dev1));
    if (!mc0 || !mc1) { fprintf(stderr, "FAIL: GPUs 0 and 1 need multicast support\n"); return 1; }
    CK(cuDevicePrimaryCtxRetain(&ctx0, dev0));
    CK(cuDevicePrimaryCtxRetain(&ctx1, dev1));
    CK(cuCtxSetCurrent(ctx0));

    CUmulticastObjectProp p = { .numDevices = 2, .handleTypes = CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR };
    size_t gran = 0;
    CK(cuMulticastGetGranularity(&gran, &p, CU_MULTICAST_GRANULARITY_RECOMMENDED));
    p.size = gran;
    CK(cuMulticastCreate(&mc, &p));
    CK(cuMulticastAddDevice(mc, dev0));
    CUdeviceptr va = 0;
    CK(cuMemAddressReserve(&va, gran, gran, 0, 0));

    pthread_t t;
    if (pthread_create(&t, NULL, late_peer, NULL)) { fprintf(stderr, "FAIL: pthread_create\n"); return 1; }
    signal(SIGALRM, on_alarm);
    alarm(30);
    double t0 = now();
    CK(cuMemMap(va, gran, 0, mc, 0));
    double took = now() - t0;
    int waited = __atomic_load_n(&joining, __ATOMIC_SEQ_CST);
    pthread_join(t, NULL);
    alarm(0);  /* after the peer returns too: a stall in its export or join fails here */
    printf("cuMemMap returned after %.2f s, %s device 1 was added\n", took, waited ? "once" : "before");

    CK(cuMemUnmap(va, gran));
    CK(cuMemAddressFree(va, gran));
    CK(cuMemRelease(mc));
    if (!waited) {
        printf("INCONCLUSIVE: this driver maps the object before every device joined; the test shows nothing\n");
        return 2;
    }
    printf("PASS\n");
    return 0;
}
