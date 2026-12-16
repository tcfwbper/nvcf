/*
SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0
*/
/*
 * NOCANCEL: the first statement of every function an app thread enters the
 * library through (libnvsnap_gpushare, libnvsnap_ibv).
 *
 * An app thread can be cancelled (pthread_cancel) at any cancellation
 * point: a condition wait, a sleep, a write. Inside the library it would
 * leave with a lock held, a gate entered or a record half made (a vop
 * range, a pend, a handoff), and every later call would wait for good. So
 * no app thread is cancelled inside: NOCANCEL disables cancellation for
 * the call and restores the caller's own state on every return (a cleanup
 * variable), whatever that state was. A cancel requested meanwhile acts at
 * the app's next cancellation point after the call. About 15 ns a call.
 *
 * tests/gpushare/host/test_nocancel.py checks from the source that every
 * entry point that can lock, wait or sleep starts with it.
 */
#ifndef NVSNAP_NOCANCEL_H
#define NVSNAP_NOCANCEL_H
#include <pthread.h>

static inline int nocancel_begin(void)
{
    int cs = PTHREAD_CANCEL_ENABLE;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, &cs);
    return cs;
}
static inline void nocancel_restore(int *cs) { pthread_setcancelstate(*cs, NULL); }
#define NOCANCEL int nocancel_cs_ __attribute__((cleanup(nocancel_restore), unused)) = nocancel_begin()

#endif
