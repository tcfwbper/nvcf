/* SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 *
 * UCX's RDMA state, released before a checkpoint and built again after it,
 * under any engine (part of libnvsnap_gpushare.so).
 *
 * CRIU cannot dump RDMA: a process holding /dev/infiniband files or
 * mappings fails the capture. NIXL (vLLM's and TRT-LLM's KV transfers)
 * holds them through UCX, with its own UCX copy loaded RTLD_LOCAL. This
 * file exports the ucp_* calls NIXL's UCX plugin makes; being preloaded,
 * they are the ones the plugin binds to. Each records what it made and
 * passes the call on to the caller's own UCX copy.
 *
 * "quiesce" (nvsnap_ucx_quiesce): new UCX work waits and outstanding work
 * drains; nothing is destroyed, and a quiesce that goes no further lets
 * it run on. "release" (nvsnap_ucx_release): every rkey, endpoint, memory
 * registration and worker, then the context, is destroyed. "load" (GPU
 * memory back at its addresses; nvsnap_ucx_rebuild): the context, workers
 * (their event fd numbers kept), active-message handlers and memory
 * registrations are made again, on the NICs the process now has, and UCX
 * work runs at "remap" or "resume".
 *
 * Endpoints and rkeys from before the release are not made again. They
 * are dead: every call on one fails with UCS_ERR_CONNECTION_RESET (closing
 * or destroying one succeeds), so no stale path reaches the memory of a
 * process this one was cloned from. The engine connects again through its
 * own error path. Its peers may hold this process's old worker address
 * and rkeys (NIXL caches them): "fabmap" lists old -> new, and a peer's
 * "remap" makes its shim replace them (the rebind).
 *
 * The app keeps its handle values. Before the first release they are
 * UCX's own; after a rebuild the library maps an old value to the new
 * object, and gives a new object whose address equals a value the app
 * still holds a stand-in value instead.
 *
 * Fails closed: the release refuses, with nothing destroyed, when any
 * loaded object imports a ucp_* call outside the set below (it could pass
 * a mapped handle on unmapped), when memory was mapped with ALLOCATE or
 * from an exported buffer (it cannot be registered again at its address),
 * when a call passed a parameter field this library does not know, or
 * when outstanding work does not drain in time.
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <dirent.h>
#include <dlfcn.h>
#include <elf.h>
#include <fcntl.h>
#include <errno.h>
#include <link.h>
#include <limits.h>
#include <linux/kcmp.h>
#include <poll.h>
#include <sched.h>
#include <pthread.h>
#include <stdarg.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <ucp/api/ucp.h>
#include <unistd.h>

#include "nvsnap_ucx.h"

#define API __attribute__((visibility("default")))

static void ux_ulog(const char *fmt, ...)
{
    char b[512];
    va_list ap;
    va_start(ap, fmt);
    int n = snprintf(b, sizeof(b), "[nvsnap-ucx %d] ", getpid());
    vsnprintf(b + n, sizeof(b) - n - 1, fmt, ap);
    va_end(ap);
    strcat(b, "\n");
    if (write(2, b, strlen(b)) < 0) {}
}

/* ---- One UCX copy's functions. --------------------------------------- */

#define UCP_FNS(X)                                                                                                  \
    X(ucs_status_t, init_version, (unsigned, unsigned, const ucp_params_t *, const ucp_config_t *, ucp_context_h *)) \
    X(void, cleanup, (ucp_context_h))                                                                              \
    X(ucs_status_t, config_read, (const char *, const char *, ucp_config_t **))                                    \
    X(ucs_status_t, config_modify, (ucp_config_t *, const char *, const char *))                                   \
    X(void, config_release, (ucp_config_t *))                                                                      \
    X(ucs_status_t, context_query, (ucp_context_h, ucp_context_attr_t *))                                          \
    X(ucs_status_t, worker_create, (ucp_context_h, const ucp_worker_params_t *, ucp_worker_h *))                   \
    X(void, worker_destroy, (ucp_worker_h))                                                                        \
    X(ucs_status_t, worker_query, (ucp_worker_h, ucp_worker_attr_t *))                                             \
    X(unsigned, worker_progress, (ucp_worker_h))                                                                   \
    X(ucs_status_t, worker_get_efd, (ucp_worker_h, int *))                                                         \
    X(ucs_status_t, worker_arm, (ucp_worker_h))                                                                    \
    X(ucs_status_t, worker_signal, (ucp_worker_h))                                                                 \
    X(void, worker_release_address, (ucp_worker_h, ucp_address_t *))                                               \
    X(ucs_status_t, worker_set_am_recv_handler, (ucp_worker_h, const ucp_am_handler_param_t *))                    \
    X(ucs_status_ptr_t, worker_flush_nbx, (ucp_worker_h, const ucp_request_param_t *))                             \
    X(ucs_status_t, ep_create, (ucp_worker_h, const ucp_ep_params_t *, ucp_ep_h *))                                \
    X(ucs_status_ptr_t, ep_close_nbx, (ucp_ep_h, const ucp_request_param_t *))                                     \
    X(ucs_status_ptr_t, ep_close_nb, (ucp_ep_h, unsigned))                                                         \
    X(ucs_status_ptr_t, ep_flush_nbx, (ucp_ep_h, const ucp_request_param_t *))                                     \
    X(ucs_status_t, ep_evaluate_perf, (ucp_ep_h, const ucp_ep_evaluate_perf_param_t *, ucp_ep_evaluate_perf_attr_t *)) \
    X(ucs_status_t, mem_map, (ucp_context_h, const ucp_mem_map_params_t *, ucp_mem_h *))                           \
    X(ucs_status_t, mem_unmap, (ucp_context_h, ucp_mem_h))                                                         \
    X(ucs_status_t, mem_query, (const ucp_mem_h, ucp_mem_attr_t *))                                                \
    X(ucs_status_t, rkey_pack, (ucp_context_h, ucp_mem_h, void **, size_t *))                                      \
    X(void, rkey_buffer_release, (void *))                                                                         \
    X(ucs_status_t, ep_rkey_unpack, (ucp_ep_h, const void *, ucp_rkey_h *))                                        \
    X(void, rkey_destroy, (ucp_rkey_h))                                                                            \
    X(ucs_status_ptr_t, put_nbx, (ucp_ep_h, const void *, size_t, uint64_t, ucp_rkey_h, const ucp_request_param_t *)) \
    X(ucs_status_ptr_t, get_nbx, (ucp_ep_h, void *, size_t, uint64_t, ucp_rkey_h, const ucp_request_param_t *))   \
    X(ucs_status_ptr_t, am_send_nbx, (ucp_ep_h, unsigned, const void *, size_t, const void *, size_t,               \
                                      const ucp_request_param_t *))                                                \
    X(ucs_status_t, request_check_status, (void *))                                                                \
    X(void, request_free, (void *))                                                                                \
    X(void, request_cancel, (ucp_worker_h, void *))

struct ux_ucpl {
    void *h;  /* the libucp, dlopen'ed RTLD_NOLOAD (kept) */
#define F(r, n, a) r(*n) a;
    UCP_FNS(F)
#undef F
};

/* ucp_* calls an importer may make: the wrapped ones, and those that take
 * no handle this library maps (passed through untouched). The GPU-device
 * calls are gpushare.c's (a live list refuses "quiesce"). */
static const char *const ux_handled[] = {
#define F(r, n, a) "ucp_" #n,
    UCP_FNS(F)
#undef F
    "ucp_get_version", "ucp_get_version_string", "ucp_lib_query",
    "ucp_device_local_mem_list_create", "ucp_device_remote_mem_list_create", "ucp_device_mem_list_release",
};

static pthread_mutex_t ux_lib_mu = PTHREAD_MUTEX_INITIALIZER;
static struct ux_ucpl ux_libs[4];
static int ux_n_libs;

/* The UCX copy in the scope of the object at addr (NIXL's plugin), else
 * the only libucp loaded; NULL when that cannot be told. */
struct ux_one { const char *self; char path[512]; int n; };

static int ux_one_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ux_one *o = arg;
    const char *b = strrchr(info->dlpi_name, '/');
    (void)size;
    b = b ? b + 1 : info->dlpi_name;
    if (strncmp(b, "libucp", 6) || (b[6] != '-' && b[6] != '.')) return 0;
    if (o->n++ == 0) snprintf(o->path, sizeof(o->path), "%s", info->dlpi_name);
    return 0;
}

static struct ux_ucpl *ux_lib_for(void *caller)
{
    Dl_info di;
    void *h = NULL, *init = NULL;
    if (dladdr(caller, &di) && di.dli_fname && (h = dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD))) {
        init = dlsym(h, "ucp_init_version");
        dlclose(h);
    }
    if (init == (void *)ucp_init_version) init = NULL;  /* ours: the caller's scope starts with the preload */
    if (init && dladdr(init, &di) && di.dli_fname) {
        h = dlopen(di.dli_fname, RTLD_LAZY | RTLD_NOLOAD);
    } else {
        struct ux_one o = { 0 };
        dl_iterate_phdr(ux_one_cb, &o);
        h = o.n == 1 ? dlopen(o.path, RTLD_LAZY | RTLD_NOLOAD) : NULL;
        if (o.n > 1) ux_ulog("a call from outside any UCX copy's scope with %d loaded: not guessing which", o.n);
    }
    if (!h) return NULL;
    pthread_mutex_lock(&ux_lib_mu);
    struct ux_ucpl *l = NULL;
    int count = __atomic_load_n(&ux_n_libs, __ATOMIC_ACQUIRE);
    for (int i = 0; !l && i < count; i++)
        if (ux_libs[i].h == h) l = &ux_libs[i];
    if (!l && count < (int)(sizeof(ux_libs) / sizeof(ux_libs[0]))) {
        l = &ux_libs[count];
        l->h = h;
#define F(r, n, a) *(void **)&l->n = dlsym(h, "ucp_" #n);
        UCP_FNS(F)
#undef F
        if (!l->init_version || l->init_version == ucp_init_version) l = NULL;
        /* A fork child keeps only fully published slots. The next lookup
         * overwrites every field of an interrupted slot. */
        else __atomic_store_n(&ux_n_libs, count + 1, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&ux_lib_mu);
    if (!l) dlclose(h);
    return l;
}

/* ---- Records. --------------------------------------------------------- */

enum ux_kind { K_CTX = 1, K_WORKER, K_EP, K_MEMH, K_RKEY, K_CONFIG, K_REQ };

struct ux_conf_mod { char *name, *value; };

/* An epoll set's entry on a worker's event fd, or on a dup of it, by the
 * number tfd it was added with (see ux_epoll_entries). */
/* An app epoll set's entry on a worker's event fd. epfd is the app's
 * number for the set, kept for logs only; own is the library's dup of the
 * set (design 4188-4189 R1'): every epoll_ctl goes through own, never
 * through the app's number, which the app may close and reuse. */
struct ux_epreg { int epfd, own, tfd; struct epoll_event ev; };
static void ux_epreg_free(struct ux_epreg *e, int n);

/* Bytes the app was given and may have sent to peers (a worker's address,
 * a packed rkey), and what they are after the latest rebuild. */
struct ux_blob { void *old; size_t old_len; void *cur; size_t cur_len; char type; };

struct ux_obj {
    enum ux_kind kind;
    void *app;            /* the value the app holds */
    void *real;           /* UCX's object now; NULL while released, or dead */
    int dead;             /* an endpoint or rkey from before a release */
    int alloc;            /* app is a separately allocated stand-in */
    int incomplete;       /* missing rebuild data after an allocation failure */
    struct ux_ucpl *lib;
    struct ux_obj *parent;   /* ctx of a worker or memh; worker of an ep; ep of an rkey */
    struct ux_blob *blobs;   /* a worker's addresses, a memh's packed rkeys, as given to the app */
    int n_blobs;
    union {
        struct {  /* K_CTX, K_CONFIG */
            unsigned major, minor;
            ucp_params_t p;
            size_t node_local_id;    /* with UX_PARAM_FIELD_NODE_LOCAL_ID in p.field_mask */
            char *name, *env_prefix, *filename;
            char *maker;             /* the file that called ucp_init, for a refusal */
            struct ux_conf_mod *mods;
            int n_mods, has_config;
            uint64_t unknown_bits;   /* field_mask bits this library cannot give UCX again */
            int config_unseen;       /* given a config this library did not see read */
        } c;
        struct {  /* K_WORKER */
            ucp_worker_params_t p;
            char *name;
            int efd;                     /* the number the app polls, or -1 */
            int real_efd;                /* UCX's own number for it (efd until a rebuild) */
            int placeholder;             /* eventfd at efd while released */
            struct ux_epreg *epr;        /* the app's epoll entries on efd and its dups, read at the release */
            int n_epr;
            int *alias;                  /* the app's other numbers for efd's file (dups), found at the release */
            int n_alias;
            ucp_am_handler_param_t am[16];
            int n_am;
            uint64_t unknown_bits;       /* field_mask bits this library cannot give UCX again */
            int am_overflow;             /* more handlers than am[] keeps */
            int sig_pending;             /* ucp_worker_signal answered while UCX work was held */
        } w;
        struct {  /* K_EP: what it takes to make it again to a rebound peer */
            ucp_ep_params_t p;
            char *name;
            unsigned char addr[128];  /* the start of the address the app gave */
            size_t addr_n;
            int revivable;
        } e;
        struct {  /* K_RKEY */
            unsigned char *buf;       /* the packed rkey the app gave, as much as was readable up to UX_RKEY_MAX */
            size_t buf_n;
        } k;
        struct {  /* K_MEMH */
            ucp_mem_map_params_t p;
            int unremappable;
        } m;
    } u;
};

static pthread_mutex_t ux_mu = PTHREAD_MUTEX_INITIALIZER;
static struct ux_obj **ux_objs;
static int ux_n_objs, ux_cap_objs, ux_pending;  /* pending creators have reserved space */

/* By app value: an open-addressing table over objs indices. */
static int *ux_tab;
static unsigned ux_tab_cap;  /* power of 2, > 2 * n_objs */

static unsigned ux_hp(void *p)
{
    uint64_t x = (uintptr_t)p;
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    return (unsigned)x;
}

/* ux_mu held. Reindexing on deletion needs no allocation. Growth
 * keeps the live table usable if the larger allocation fails. */
static void ux_tab_rebuild(void)
{
    unsigned cap = ux_tab_cap;
    for (unsigned i = 0; i < cap; i++) ux_tab[i] = -1;
    for (int k = 0; k < ux_n_objs; k++) {
        unsigned i = ux_hp(ux_objs[k]->app) & (cap - 1);
        while (ux_tab[i] >= 0) i = (i + 1) & (cap - 1);
        ux_tab[i] = k;
    }
}

/* ux_mu held */
static struct ux_obj *ux_find(void *app, enum ux_kind ux_kind)
{
    if (!app || !ux_tab) return NULL;
    for (unsigned i = ux_hp(app) & (ux_tab_cap - 1); ux_tab[i] >= 0; i = (i + 1) & (ux_tab_cap - 1))
        if (ux_objs[ux_tab[i]]->app == app && ux_objs[ux_tab[i]]->kind == ux_kind) return ux_objs[ux_tab[i]];
    return NULL;
}

/* ux_mu held: is app a value the app holds for some object? */
static int ux_held(void *app)
{
    if (!app || !ux_tab) return 0;
    for (unsigned i = ux_hp(app) & (ux_tab_cap - 1); ux_tab[i] >= 0; i = (i + 1) & (ux_tab_cap - 1))
        if (ux_objs[ux_tab[i]]->app == app) return 1;
    return 0;
}

/* Reserve before calling UCX. Other creators, including callbacks,
 * can run while ux_mu is dropped for the provider call. */
static int ux_reserve(void)
{
    unsigned need = (unsigned)ux_n_objs + ux_pending + 1;
    if (need > (unsigned)ux_cap_objs) {
        if (ux_cap_objs > INT_MAX / 2) return -1;
        int cap = ux_cap_objs ? 2 * ux_cap_objs : 64;
        struct ux_obj **v = realloc(ux_objs, cap * sizeof(*v));
        if (!v) return -1;
        ux_objs = v;
        ux_cap_objs = cap;
    }
    if (need >= ux_tab_cap / 2) {
        if (ux_tab_cap > UINT_MAX / 2) return -1;
        unsigned cap = ux_tab_cap ? 2 * ux_tab_cap : 128;
        int *tab = malloc(cap * sizeof(*tab));
        if (!tab) return -1;
        free(ux_tab);
        ux_tab = tab;
        ux_tab_cap = cap;
        ux_tab_rebuild();
    }
    ux_pending++;
    return 0;
}

/* ux_mu held. A reserved record needs no more memory to be published.
 * Keep its stand-in only if UCX reused an application handle. */
static void *ux_add(struct ux_obj *o)
{
    /* A provider callback may have forked. The child discarded the
     * reservation and refuses further use of inherited handles. */
    if (ux_inherited) return o->real;
    if (o->kind == K_CONFIG || !ux_held(o->real)) {
        if (o->alloc) free(o->app);
        o->alloc = 0;
        o->app = o->real;
    }
    unsigned i = ux_hp(o->app) & (ux_tab_cap - 1);
    while (ux_tab[i] >= 0) i = (i + 1) & (ux_tab_cap - 1);
    ux_tab[i] = ux_n_objs;
    ux_objs[ux_n_objs++] = o;
    ux_pending--;
    return o->app;
}

static void ux_free_obj(struct ux_obj *o)
{
    if (o->kind == K_CTX || o->kind == K_CONFIG) {
        free(o->u.c.name);
        free(o->u.c.env_prefix);
        free(o->u.c.filename);
        free(o->u.c.maker);
        for (int i = 0; i < o->u.c.n_mods; i++) free(o->u.c.mods[i].name), free(o->u.c.mods[i].value);
        free(o->u.c.mods);
    }
    if (o->kind == K_EP) free(o->u.e.name);
    if (o->kind == K_RKEY) free(o->u.k.buf);
    if (o->kind == K_WORKER) {
        free(o->u.w.name);
        ux_epreg_free(o->u.w.epr, o->u.w.n_epr);
        free(o->u.w.alias);
        if (o->u.w.placeholder >= 0) close(o->u.w.placeholder);
    }
    for (int i = 0; i < o->n_blobs; i++) free(o->blobs[i].old), free(o->blobs[i].cur);
    free(o->blobs);
    if (o->alloc) free(o->app);
    free(o);
}

/* ux_mu held: remember bytes given to the app for o (once). */
static void ux_keep_blob(struct ux_obj *o, char type, const void *p, size_t len)
{
    for (int i = 0; i < o->n_blobs; i++)
        if (o->blobs[i].old_len == len && !memcmp(o->blobs[i].old, p, len)) return;
    void *copy = malloc(len ? len : 1);
    struct ux_blob *v = copy && o->n_blobs < INT_MAX ? realloc(o->blobs, (o->n_blobs + 1) * sizeof(*v)) : NULL;
    if (!v) {
        free(copy);
        o->incomplete = 1;
        return;
    }
    memcpy(copy, p, len);
    o->blobs = v;
    o->blobs[o->n_blobs++] = (struct ux_blob){ copy, len, NULL, 0, type };
}

/* Peers' old -> new bytes ("remap"): a stale address or rkey the app
 * passes on is replaced by its peer's current one. */
static struct ux_blob *ux_rb;
static int ux_n_rb;

/* ux_mu held: the peer's current bytes for p (of type), or NULL. The first
 * 8 bytes (UCX's header: worker id, md map) are compared before the rest,
 * so a shorter blob of another peer is not read past its header. */
static const struct ux_blob *ux_rebound(char type, const void *p)
{
    for (int i = 0; p && i < ux_n_rb; i++) {
        const struct ux_blob *b = &ux_rb[i];
        size_t h = b->old_len < 8 ? b->old_len : 8;
        if (b->type == type && !memcmp(p, b->old, h) && !memcmp(p, b->old, b->old_len)) return b;
    }
    return NULL;
}

/* ---- Objects that can hold a handle this library maps. ----------------- */

/* The import audit at "quiesce" looks only at objects that can hold a
 * handle this library maps: each object that called an intercepted call
 * with one (or made a context), and the libraries those need, transitively.
 * A library that imports calls this library does not handle but holds no
 * handle (HPC-X's libopen-pal under pml=ob1, which lists libucp as needed
 * and never makes a context) does not refuse. Each holder is kept as the
 * address span of its loaded segments; a call from outside every loaded
 * object (generated code), or more holders than the table keeps, makes the
 * audit look at every loaded object, as before.
 *
 * The caller is told by the call's return address, which alone can name
 * the wrong object: a function that ends in a call to UCX may jump to it
 * (a tail call, as optimized code does), and the return address is then
 * its own caller's, maybe in another object. So the call instruction
 * before the return address is read too (see ux_call_target). Only when
 * it calls this library, directly or through a PLT or GOT entry, is the
 * object at the return address the caller alone. When it calls a function
 * in an object that imports the UCX call made, that object is noted as
 * well (it made the call by a tail call). Otherwise (a call through a
 * register, a chain of tail calls through an object that does not import
 * the UCX call, code this cannot read) every loaded object importing that
 * call is noted. One residual: two tail calls in a row, through an object
 * that imports the UCX call itself, name that object and not the last. */
struct ux_span { uintptr_t lo, hi; };
static struct ux_span ux_holders[64];
static int ux_n_holders;        /* entries before it are written; read without a lock */
static int ux_holders_unknown;  /* audit every loaded object */
static pthread_mutex_t ux_holder_mu = PTHREAD_MUTEX_INITIALIZER;

static int ux_imports(const struct dl_phdr_info *info, const char *name);

/* The span of an object's loaded segments. */
static struct ux_span ux_obj_span(const struct dl_phdr_info *info)
{
    struct ux_span sp = { UINTPTR_MAX, 0 };
    for (int i = 0; i < info->dlpi_phnum; i++) {
        if (info->dlpi_phdr[i].p_type != PT_LOAD) continue;
        uintptr_t lo = info->dlpi_addr + info->dlpi_phdr[i].p_vaddr, hi = lo + info->dlpi_phdr[i].p_memsz;
        if (lo < sp.lo) sp.lo = lo;
        if (hi > sp.hi) sp.hi = hi;
    }
    return sp;
}

/* The object with a readable loaded segment holding [a, a + n): its span,
 * and (fn given) whether it imports fn. */
struct ux_place { uintptr_t a; size_t n; const char *fn; struct ux_span sp; int found, imports; };

static int ux_place_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ux_place *p = arg;
    (void)size;
    for (int i = 0; i < info->dlpi_phnum; i++) {
        const ElfW(Phdr) *ph = &info->dlpi_phdr[i];
        if (ph->p_type != PT_LOAD || !(ph->p_flags & PF_R)) continue;
        uintptr_t lo = info->dlpi_addr + ph->p_vaddr, hi = lo + ph->p_memsz;
        if (p->a < lo || p->a + p->n > hi || p->a + p->n < p->a) continue;
        p->sp = ux_obj_span(info);
        p->found = 1;
        p->imports = p->fn && ux_imports(info, p->fn);
        return 1;
    }
    return 0;
}

static int ux_place(uintptr_t a, size_t n, const char *fn, struct ux_place *p)
{
    *p = (struct ux_place){ a, n, fn, { 0, 0 }, 0, 0 };
    dl_iterate_phdr(ux_place_cb, p);
    return p->found;
}

static int ux_known_holder(uintptr_t a)
{
    int n = __atomic_load_n(&ux_n_holders, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (a >= ux_holders[i].lo && a < ux_holders[i].hi) return 1;
    return 0;
}

/* The pointer in a loaded object at slot (a GOT entry), or 0. */
static uintptr_t ux_slot(uintptr_t slot)
{
    struct ux_place p;
    uintptr_t v = 0;
    if (ux_place(slot, sizeof(v), NULL, &p)) memcpy(&v, (const void *)slot, sizeof(v));
    return v;
}

/* Where a call to t goes: through a PLT entry, the function its GOT entry
 * names (0 if unreadable); else t. */
static uintptr_t ux_plt_target(uintptr_t t)
{
    struct ux_place p;
    if (!ux_place(t, 16, NULL, &p)) return t;
#if defined(__x86_64__)
    const unsigned char *b = (const unsigned char *)t;
    int i = 0;
    if (b[0] == 0xf3 && b[1] == 0x0f && b[2] == 0x1e && b[3] == 0xfa) i = 4;  /* endbr64 (.plt.sec) */
    if (b[i] == 0xf2) i++;                                                    /* bnd */
    if (b[i] == 0xff && b[i + 1] == 0x25) {                                   /* jmp *disp32(%rip) */
        int32_t d;
        memcpy(&d, b + i + 2, sizeof(d));
        return ux_slot(t + i + 6 + (intptr_t)d);
    }
#elif defined(__aarch64__)
    uint32_t w[4];
    memcpy(w, (const void *)t, sizeof(w));
    int i = w[0] == 0xd503245fu;  /* bti c */
    if ((w[i] & 0x9f00001fu) == 0x90000010u && (w[i + 1] & 0xffc003ffu) == 0xf9400211u) {  /* adrp x16; ldr x17, [x16, #] */
        int64_t imm = (int64_t)(((w[i] >> 29) & 3) | (((w[i] >> 5) & 0x7ffff) << 2));
        imm = (int64_t)((uint64_t)imm << 43) >> 43;
        uintptr_t page = ((t + 4 * i) & ~(uintptr_t)0xfff) + (uintptr_t)(imm * 4096);
        return ux_slot(page + ((w[i + 1] >> 10) & 0xfff) * 8);
    }
#endif
    return t;
}

/* The function the call instruction just before ra calls (through a PLT or
 * GOT entry, the function it resolves to), or 0 when that cannot be read:
 * a call through a register, or an architecture this does not decode. */
static uintptr_t ux_call_target(uintptr_t ra)
{
    struct ux_place p;
#if defined(__x86_64__)
    if (ra < 6 || !ux_place(ra - 6, 6, NULL, &p)) return 0;
    const unsigned char *b = (const unsigned char *)(ra - 6);
    int32_t d;
    if (b[1] == 0xe8) {  /* call rel32 */
        memcpy(&d, b + 2, sizeof(d));
        return ux_plt_target(ra + (intptr_t)d);
    }
    if (b[0] == 0xff && b[1] == 0x15) {  /* call *disp32(%rip) (-fno-plt) */
        memcpy(&d, b + 2, sizeof(d));
        return ux_slot(ra + (intptr_t)d);
    }
#elif defined(__aarch64__)
    uint32_t w;
    if (ra < 4 || !ux_place(ra - 4, 4, NULL, &p)) return 0;
    memcpy(&w, (const void *)(ra - 4), sizeof(w));
    if ((w & 0xfc000000u) == 0x94000000u) {  /* bl imm26 */
        int64_t off = (int64_t)((int32_t)(w << 6) >> 6) * 4;
        return ux_plt_target(ra - 4 + (uintptr_t)off);
    }
#else
    (void)p;
    (void)ra;
#endif
    return 0;
}

/* This library's own span. */
static struct ux_span ux_self(void)
{
    static struct ux_span self;
    if (!__atomic_load_n(&self.hi, __ATOMIC_ACQUIRE)) {
        struct ux_place p;
        if (ux_place((uintptr_t)&ux_self, 1, NULL, &p)) {
            self.lo = p.sp.lo;
            __atomic_store_n(&self.hi, p.sp.hi, __ATOMIC_RELEASE);
        }
    }
    return self;
}

/* Objects importing fn, each noted at most once per pass. */
struct ux_importers { const char *fn; struct ux_span sp[64]; int n, full; };

static int ux_importers_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ux_importers *im = arg;
    (void)size;
    if (!ux_imports(info, im->fn)) return 0;
    if (im->n == (int)(sizeof(im->sp) / sizeof(im->sp[0]))) {
        im->full = 1;
        return 1;
    }
    im->sp[im->n++] = ux_obj_span(info);
    return 0;
}

/* Call sites looked at already (return address and the call made), so a
 * progress loop looks once. Written under ux_holder_mu, read without. */
#define UX_SITES 1024
static struct { uintptr_t ra; const char *fn; } ux_sites[UX_SITES];
static int ux_n_sites;

static unsigned ux_site_slot(uintptr_t ra, const char *fn)
{
    return ux_hp((void *)(ra ^ (uintptr_t)fn)) & (UX_SITES - 1);
}

static int ux_site_known(uintptr_t ra, const char *fn)
{
    for (unsigned i = ux_site_slot(ra, fn), k = 0; k < UX_SITES; i = (i + 1) & (UX_SITES - 1), k++) {
        uintptr_t r = __atomic_load_n(&ux_sites[i].ra, __ATOMIC_ACQUIRE);
        if (!r) return 0;
        if (r == ra && ux_sites[i].fn == fn) return 1;
    }
    return 0;
}

/* ux_holder_mu held */
static int ux_add_holder(struct ux_span sp)
{
    if (ux_known_holder(sp.lo)) return 0;
    if (ux_n_holders == (int)(sizeof(ux_holders) / sizeof(ux_holders[0]))) return -1;
    ux_holders[ux_n_holders] = sp;
    __atomic_store_n(&ux_n_holders, ux_n_holders + 1, __ATOMIC_RELEASE);
    return 0;
}

/* The object that called fn, whose return address is ra, can hold a handle
 * (and those that may have made the call by a tail call: see above). */
static void ux_note_holder(const void *ra_, const char *fn)
{
    uintptr_t ra = (uintptr_t)ra_;
    if (__atomic_load_n(&ux_holders_unknown, __ATOMIC_ACQUIRE) || ux_site_known(ra, fn)) return;
    struct ux_importers im = { fn, { { 0, 0 } }, 0, 0 };
    struct ux_place at, by;
    int all = !ux_place(ra, 1, NULL, &at), via = 0, everyone = 0;
    if (!all) {
        uintptr_t f = ux_call_target(ra);
        struct ux_span self = ux_self();
        if (f && f >= self.lo && f < self.hi) {
        } else if (f && ux_place(f, 1, fn, &by) && by.imports) {
            via = 1;
        } else {
            everyone = 1;
            dl_iterate_phdr(ux_importers_cb, &im);
            all = im.full;
        }
    }
    pthread_mutex_lock(&ux_holder_mu);
    if (!all) all = ux_add_holder(at.sp) < 0 || (via && ux_add_holder(by.sp) < 0);
    for (int i = 0; !all && everyone && i < im.n; i++) all = ux_add_holder(im.sp[i]) < 0;
    if (!all && !ux_site_known(ra, fn)) {
        if (ux_n_sites >= UX_SITES * 3 / 4) all = 1;
        else {
            unsigned i = ux_site_slot(ra, fn);
            while (ux_sites[i].ra) i = (i + 1) & (UX_SITES - 1);
            ux_sites[i].fn = fn;
            __atomic_store_n(&ux_sites[i].ra, ra, __ATOMIC_RELEASE);
            ux_n_sites++;
        }
    }
    if (all) __atomic_store_n(&ux_holders_unknown, 1, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&ux_holder_mu);
}

/* o, noting its caller as a holder when the call names a handle we map.
 * Wraps ux_take and ux_look in the API functions, so the return address is
 * the app's, and fn the UCX call it made. */
static inline struct ux_obj *ux_held_by(struct ux_obj *o, const void *ra, const char *fn)
{
    if (o) ux_note_holder(ra, fn);
    return o;
}

/* The record behind an app value, taken out of the table before the call
 * that destroys it goes to UCX: UCX may call back into the app from that
 * call (an endpoint's error handler closing it again), and a nested call
 * must find nothing, as without this library. The caller frees it. */
static struct ux_obj *ux_take(void *app, enum ux_kind kind)
{
    pthread_mutex_lock(&ux_mu);
    struct ux_obj *o = ux_find(app, kind);
    if (o) {
        for (int k = 0; k < ux_n_objs; k++)
            if (ux_objs[k] == o) {
                ux_objs[k] = ux_objs[--ux_n_objs];
                break;
            }
        for (int k = 0; k < ux_n_objs; k++)
            if (ux_objs[k]->parent == o) ux_objs[k]->parent = NULL;  /* rkeys outlive their endpoint */
        ux_tab_rebuild();
    }
    pthread_mutex_unlock(&ux_mu);
    return o;
}
#define ux_take(app, kind) ux_held_by(ux_take(app, kind), __builtin_return_address(0), __func__)

/* Reserve a record and an unambiguous stand-in before UCX can create
 * anything. The record itself is live for exactly the handle's lifetime.
 * Its address might itself be a value held over from a rebuild. */
static struct ux_obj *ux_new_obj(enum ux_kind kind, void *real, struct ux_ucpl *lib, struct ux_obj *parent)
{
    struct ux_obj *o = calloc(1, sizeof(*o));
    if (!o) return NULL;
    o->kind = kind;
    o->real = real;
    o->lib = lib;
    o->parent = parent;
    if (kind == K_WORKER) o->u.w.efd = o->u.w.real_efd = o->u.w.placeholder = -1;
    pthread_mutex_lock(&ux_mu);
    o->alloc = kind != K_CONFIG && ux_held(o);
    o->app = o->alloc ? malloc(1) : o;
    if (!o->app || (o->alloc && ux_held(o->app)) || ux_reserve()) {
        pthread_mutex_unlock(&ux_mu);
        ux_free_obj(o);
        return NULL;
    }
    pthread_mutex_unlock(&ux_mu);
    return o;
}

static void ux_cancel_obj(struct ux_obj *o)
{
    if (!o) return;
    pthread_mutex_lock(&ux_mu);
    if (!ux_inherited) ux_pending--;
    pthread_mutex_unlock(&ux_mu);
    ux_free_obj(o);
}

/* ---- The gate: new work waits while released. ------------------------- */

static int ux_released;          /* 1 from the release until the rebuild */
/* A rebuild failed part way (nvsnap_ucx_rebuild): what it made again is
 * live beside what it did not, a worker's stand-in event fd is closed, and
 * nothing tells the two apart. For good: every later rebuild, load or
 * revive refuses and touches nothing (no second ucp_init into a live
 * context, no map over a live handle), UCX work keeps waiting, and the
 * process must be replaced. Set under ux_mu. */
static int ux_poisoned;
#define UX_POISONED_ERR "err UCX could not be made again before (see the log): it is half made again and never " \
                        "rebuilt: the process must be replaced"
static int ux_closed;            /* new work waits */
static int ux_inflight;          /* calls inside UCX */
static int ux_outstanding;       /* UCX-allocated requests not yet freed */
static unsigned ux_generation;   /* rebuilds so far */
static pthread_mutex_t ux_gate_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t ux_gate_cv = PTHREAD_COND_INITIALIZER;

/* Set on the control thread while it progresses workers with the gate
 * closed (ux_drain): a completion callback UCX runs from that progress may
 * call UCX again (send the next message, free its request), and must not
 * wait for the gate this same thread holds closed. */
static __thread int ux_driving;

/* Set (with ux_driving) on the thread that force-closes endpoints at the
 * release: a callback UCX runs from that close's progress (a send it
 * cancels) may close or destroy what it holds, but makes nothing new and
 * sends nothing, as UCX is going (UCS_ERR_CANCELED). */
static __thread int ux_releasing;
#define UX_NOT_RELEASING(ret) \
    do { if (ux_releasing) return (ret); } while (0)

/* Enter UCX for work that may wait (wait = 1) or not (returns -1 while
 * released: progress and queries on a released worker do nothing). */
static int ux_enter(int wait)
{
    for (;;) {
        __atomic_add_fetch(&ux_inflight, 1, __ATOMIC_SEQ_CST);
        if (!__atomic_load_n(&ux_closed, __ATOMIC_SEQ_CST) || ux_driving) return 0;
        __atomic_sub_fetch(&ux_inflight, 1, __ATOMIC_SEQ_CST);
        if (!wait) return -1;
        pthread_mutex_lock(&ux_gate_mu);
        while (ux_closed) pthread_cond_wait(&ux_gate_cv, &ux_gate_mu);
        pthread_mutex_unlock(&ux_gate_mu);
    }
}

static void ux_leave(void)
{
    shim_image();
    if (!ux_inherited) __atomic_sub_fetch(&ux_inflight, 1, __ATOMIC_SEQ_CST);
}

/* Enter UCX for a call on a request, which never waits: the drain needs
 * the app's threads to free requests while UCX work is held. -1 (nothing
 * to do in UCX) while released, when every UCX request is gone: a request
 * UCX allocated cannot outlive a release (the quiesce drains until the app
 * has freed each one), so a request then is the app's own storage, or one
 * it freed already. Counted apart from ux_inflight: such calls destroy no
 * worker, and an app polling a request's status while the drain runs must
 * not keep the drain from progressing the worker that completes it. The
 * release waits for those inside (ux_wait_requests); leave with
 * ux_leave_req. */
static int ux_inflight_req;

static int ux_enter_nowait(void)
{
    __atomic_add_fetch(&ux_inflight_req, 1, __ATOMIC_SEQ_CST);
    if (!__atomic_load_n(&ux_released, __ATOMIC_SEQ_CST) || ux_driving) return 0;
    __atomic_sub_fetch(&ux_inflight_req, 1, __ATOMIC_SEQ_CST);
    return -1;
}

static void ux_leave_req(void)
{
    shim_image();
    if (!ux_inherited) __atomic_sub_fetch(&ux_inflight_req, 1, __ATOMIC_SEQ_CST);
}

/* At the release, with ux_released set: wait for request calls that
 * entered before they could see it (they do not wait, and finish at once). */
static void ux_wait_requests(void)
{
    while (__atomic_load_n(&ux_inflight_req, __ATOMIC_SEQ_CST)) sched_yield();
}

static void ux_deliver_signals(void);

static void ux_open_gate(void)
{
    pthread_mutex_lock(&ux_gate_mu);
    __atomic_store_n(&ux_closed, 0, __ATOMIC_SEQ_CST);
    pthread_cond_broadcast(&ux_gate_cv);
    pthread_mutex_unlock(&ux_gate_mu);
    ux_deliver_signals();
}

static void ux_track(ucs_status_ptr_t r, const ucp_request_param_t *p)
{
    if (UCS_PTR_IS_PTR(r) && !(p && (p->op_attr_mask & UCP_OP_ATTR_FIELD_REQUEST)))
        __atomic_add_fetch(&ux_outstanding, 1, __ATOMIC_SEQ_CST);
}

#define DEAD_PTR UCS_STATUS_PTR(UCS_ERR_CONNECTION_RESET)

/* ---- Context and config. --------------------------------------------- */

/* The provider call already succeeded. A missing copy must prevent
 * capture while this object or a context using this config is live. */
static char *ux_dup(struct ux_obj *o, const char *s)
{
    char *copy = s ? strdup(s) : NULL;
    if (s && !copy) o->incomplete = 1;
    return copy;
}

/* ucp_params_t's node_local_id (field_mask bit 9; in UCX 1.22's headers,
 * not in 1.16's): Open MPI 5's pml/ucx and osc/ucx set it. It follows name
 * in the structure. The headers this library is built against may predate
 * it, so it is read and given again at that place, not by member: a caller
 * that sets the bit was built with the field there, and a UCX that took
 * the bit at the first init takes it again. */
#define UX_PARAM_FIELD_NODE_LOCAL_ID (1ULL << 9)
#define UX_NODE_LOCAL_ID_AT (offsetof(ucp_params_t, name) + sizeof(const char *))

/* ucp_params_t with room for node_local_id, whichever headers this is built with. */
struct ux_params { ucp_params_t p; size_t room; };
_Static_assert(UX_NODE_LOCAL_ID_AT + sizeof(size_t) <= sizeof(struct ux_params), "node_local_id fits");

static const uint64_t ux_ctx_known = UCP_PARAM_FIELD_FEATURES | UCP_PARAM_FIELD_REQUEST_SIZE |
    UCP_PARAM_FIELD_REQUEST_INIT | UCP_PARAM_FIELD_REQUEST_CLEANUP | UCP_PARAM_FIELD_TAG_SENDER_MASK |
    UCP_PARAM_FIELD_MT_WORKERS_SHARED | UCP_PARAM_FIELD_ESTIMATED_NUM_EPS | UCP_PARAM_FIELD_ESTIMATED_NUM_PPN |
    UCP_PARAM_FIELD_NAME | UX_PARAM_FIELD_NODE_LOCAL_ID;

/* The file name of the object holding addr (the caller of ucp_init), for a
 * refusal to name. */
static char *ux_maker(const void *addr)
{
    Dl_info di;
    const char *f = dladdr(addr, &di) && di.dli_fname && di.dli_fname[0] ? di.dli_fname : "the program";
    const char *b = strrchr(f, '/');
    return strndup(b ? b + 1 : f, 64);
}

/* The first call after _Fork can be a config or request operation that
 * bypasses the work gate. Check before touching any UCX state, including
 * TLS. Unknown handles normally pass through to UCX, unsafe in a child
 * that inherited stand-ins or an unfinished operation. */
#define UX_CALL(ret) \
    NOCANCEL;        \
    if (ucx_child_refused()) return ret

/* Config calls are outside the work gate. A fork can see an empty
 * registry between entering config_read and recording the result, or
 * after removing the last config but before its release returns. */
static int ux_configuring;
static void ux_config_done(int *unused)
{
    (void)unused;
    shim_image();
    if (!ux_inherited) __atomic_sub_fetch(&ux_configuring, 1, __ATOMIC_SEQ_CST);
}
#define UX_CONFIG_CALL(ret) \
    UX_CALL(ret); \
    int configuring __attribute__((cleanup(ux_config_done), unused)) = \
        __atomic_add_fetch(&ux_configuring, 1, __ATOMIC_SEQ_CST)

API ucs_status_t ucp_config_read(const char *env_prefix, const char *filename, ucp_config_t **config_p)
{
    UX_CONFIG_CALL(UCS_ERR_CANCELED);
    struct ux_ucpl *l = ux_lib_for(__builtin_return_address(0));
    if (!l) return UCS_ERR_NO_ELEM;
    struct ux_obj *o = ux_new_obj(K_CONFIG, NULL, l, NULL);
    if (!o) return UCS_ERR_NO_MEMORY;
    ucs_status_t s = l->config_read(env_prefix, filename, config_p);
    if (s != UCS_OK) {
        ux_cancel_obj(o);
        return s;
    }
    o->real = *config_p;
    o->u.c.env_prefix = ux_dup(o, env_prefix);
    o->u.c.filename = ux_dup(o, filename);
    pthread_mutex_lock(&ux_mu);
    ux_add(o);
    pthread_mutex_unlock(&ux_mu);
    return s;
}

API ucs_status_t ucp_config_modify(ucp_config_t *config, const char *name, const char *value)
{
    UX_CONFIG_CALL(UCS_ERR_CANCELED);
    pthread_mutex_lock(&ux_mu);
    struct ux_obj *o = ux_find(config, K_CONFIG);
    pthread_mutex_unlock(&ux_mu);
    struct ux_ucpl *l = o ? o->lib : ux_lib_for(__builtin_return_address(0));
    if (!l) return UCS_ERR_NO_ELEM;
    ucs_status_t s = l->config_modify(config, name, value);
    if (s == UCS_OK && o) {
        pthread_mutex_lock(&ux_mu);
        struct ux_conf_mod *mods = o->u.c.n_mods < INT_MAX ?
            realloc(o->u.c.mods, (o->u.c.n_mods + 1) * sizeof(*mods)) : NULL;
        if (!mods) o->incomplete = 1;
        else {
            o->u.c.mods = mods;
            mods[o->u.c.n_mods++] = (struct ux_conf_mod){ ux_dup(o, name), ux_dup(o, value) };
        }
        pthread_mutex_unlock(&ux_mu);
    }
    return s;
}

API void ucp_config_release(ucp_config_t *config)
{
    UX_CONFIG_CALL();
    pthread_mutex_lock(&ux_mu);
    struct ux_obj *o = ux_find(config, K_CONFIG);
    if (o) {
        for (int k = 0; k < ux_n_objs; k++)
            if (ux_objs[k] == o) { ux_objs[k] = ux_objs[--ux_n_objs]; break; }
        ux_tab_rebuild();
    }
    pthread_mutex_unlock(&ux_mu);
    struct ux_ucpl *l = o ? o->lib : ux_lib_for(__builtin_return_address(0));
    if (l) l->config_release(config);
    if (o) ux_free_obj(o);
}

#undef UX_CONFIG_CALL

API ucs_status_t ucp_init_version(unsigned api_major_version, unsigned api_minor_version, const ucp_params_t *params,
                                  const ucp_config_t *config, ucp_context_h *context_p)
{
    UX_CALL(UCS_ERR_CANCELED);
    UX_NOT_RELEASING(UCS_ERR_CANCELED);
    struct ux_ucpl *l = ux_lib_for(__builtin_return_address(0));
    if (!l) return UCS_ERR_NO_ELEM;
    char *maker = ux_maker(__builtin_return_address(0));
    start_ctl(); /* "quiesce" must reach a process that uses UCX */
    ux_enter(1);
    struct ux_obj *o = ux_new_obj(K_CTX, NULL, l, NULL);
    if (!o) {
        free(maker);
        ux_leave();
        return UCS_ERR_NO_MEMORY;
    }
    o->u.c.maker = maker;
    if (!maker) o->incomplete = 1;
    ucs_status_t s = l->init_version(api_major_version, api_minor_version, params, config, context_p);
    if (s != UCS_OK) {
        ux_cancel_obj(o);
        ux_leave();
        return s;
    }
    o->real = *context_p;
    o->u.c.major = api_major_version;
    o->u.c.minor = api_minor_version;
    ux_note_holder(__builtin_return_address(0), __func__);
    uint64_t fm = params->field_mask;
    o->u.c.unknown_bits = fm & ~ux_ctx_known;
    o->u.c.p.field_mask = fm & ux_ctx_known;
    if (fm & UCP_PARAM_FIELD_FEATURES) o->u.c.p.features = params->features;
    if (fm & UCP_PARAM_FIELD_REQUEST_SIZE) o->u.c.p.request_size = params->request_size;
    if (fm & UCP_PARAM_FIELD_REQUEST_INIT) o->u.c.p.request_init = params->request_init;
    if (fm & UCP_PARAM_FIELD_REQUEST_CLEANUP) o->u.c.p.request_cleanup = params->request_cleanup;
    if (fm & UCP_PARAM_FIELD_TAG_SENDER_MASK) o->u.c.p.tag_sender_mask = params->tag_sender_mask;
    if (fm & UCP_PARAM_FIELD_MT_WORKERS_SHARED) o->u.c.p.mt_workers_shared = params->mt_workers_shared;
    if (fm & UCP_PARAM_FIELD_ESTIMATED_NUM_EPS) o->u.c.p.estimated_num_eps = params->estimated_num_eps;
    if (fm & UCP_PARAM_FIELD_ESTIMATED_NUM_PPN) o->u.c.p.estimated_num_ppn = params->estimated_num_ppn;
    if (fm & UCP_PARAM_FIELD_NAME) o->u.c.name = ux_dup(o, params->name);
    if (fm & UX_PARAM_FIELD_NODE_LOCAL_ID)
        memcpy(&o->u.c.node_local_id, (const char *)params + UX_NODE_LOCAL_ID_AT, sizeof(o->u.c.node_local_id));
    pthread_mutex_lock(&ux_mu);
    struct ux_obj *c = config ? ux_find((void *)config, K_CONFIG) : NULL;
    o->u.c.config_unseen = config && !c;
    if (c) {
        o->u.c.has_config = 1;
        if (c->incomplete) o->incomplete = 1;
        o->u.c.env_prefix = ux_dup(o, c->u.c.env_prefix);
        o->u.c.filename = ux_dup(o, c->u.c.filename);
        if (c->u.c.n_mods && !(o->u.c.mods = calloc(c->u.c.n_mods, sizeof(*o->u.c.mods)))) o->incomplete = 1;
        else {
            for (int i = 0; i < c->u.c.n_mods; i++)
                o->u.c.mods[i] = (struct ux_conf_mod){ ux_dup(o, c->u.c.mods[i].name), ux_dup(o, c->u.c.mods[i].value) };
            o->u.c.n_mods = c->u.c.n_mods;
        }
    }
    *context_p = ux_add(o);
    pthread_mutex_unlock(&ux_mu);
    ux_leave();
    return s;
}

/* The object behind an app value of a kind; on NULL the call is not ours
 * to map (a value this library never saw): pass it on as it is. */
static struct ux_obj *ux_look(void *app, enum ux_kind ux_kind)
{
    NOCANCEL;
    pthread_mutex_lock(&ux_mu);
    struct ux_obj *o = ux_find(app, ux_kind);
    pthread_mutex_unlock(&ux_mu);
    return o;
}
#define ux_look(app, kind) ux_held_by(ux_look(app, kind), __builtin_return_address(0), __func__)

#define UREAL(o, app) ((o) ? (o)->real : (void *)(app))
#define ULIB(o) ((o) ? (o)->lib : ux_lib_for(__builtin_return_address(0)))

API void ucp_cleanup(ucp_context_h context)
{
    UX_CALL();
    ux_enter(1);
    struct ux_obj *o = ux_take(context, K_CTX);
    struct ux_ucpl *l = ULIB(o);
    if (l) l->cleanup(UREAL(o, context));
    if (o) ux_free_obj(o);
    ux_leave();
}

API ucs_status_t ucp_context_query(ucp_context_h context, ucp_context_attr_t *attr)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *o = ux_look(context, K_CTX);
    struct ux_ucpl *l = ULIB(o);
    ucs_status_t s = l ? l->context_query(UREAL(o, context), attr) : UCS_ERR_NO_ELEM;
    ux_leave();
    return s;
}

/* ---- Workers. --------------------------------------------------------- */

static const uint64_t ux_worker_known = UCP_WORKER_PARAM_FIELD_THREAD_MODE | UCP_WORKER_PARAM_FIELD_CPU_MASK |
    UCP_WORKER_PARAM_FIELD_EVENTS | UCP_WORKER_PARAM_FIELD_USER_DATA | UCP_WORKER_PARAM_FIELD_EVENT_FD |
    UCP_WORKER_PARAM_FIELD_FLAGS | UCP_WORKER_PARAM_FIELD_NAME | UCP_WORKER_PARAM_FIELD_AM_ALIGNMENT |
    UCP_WORKER_PARAM_FIELD_CLIENT_ID;

API ucs_status_t ucp_worker_create(ucp_context_h context, const ucp_worker_params_t *params, ucp_worker_h *worker_p)
{
    UX_CALL(UCS_ERR_CANCELED);
    UX_NOT_RELEASING(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *c = ux_look(context, K_CTX);
    struct ux_ucpl *l = ULIB(c);
    if (!l) {
        ux_leave();
        return UCS_ERR_NO_ELEM;
    }
    struct ux_obj *o = c ? ux_new_obj(K_WORKER, NULL, l, c) : NULL;
    if (c && !o) {
        ux_leave();
        return UCS_ERR_NO_MEMORY;
    }
    ucs_status_t s = l->worker_create(UREAL(c, context), params, worker_p);
    if (s != UCS_OK || !c) {
        ux_cancel_obj(o);
        ux_leave();
        return s;
    }
    o->real = *worker_p;
    uint64_t fm = params->field_mask;
    o->u.w.unknown_bits = fm & ~ux_worker_known;
    o->u.w.p.field_mask = fm & ux_worker_known;
    if (fm & UCP_WORKER_PARAM_FIELD_THREAD_MODE) o->u.w.p.thread_mode = params->thread_mode;
    if (fm & UCP_WORKER_PARAM_FIELD_CPU_MASK) o->u.w.p.cpu_mask = params->cpu_mask;
    if (fm & UCP_WORKER_PARAM_FIELD_EVENTS) o->u.w.p.events = params->events;
    if (fm & UCP_WORKER_PARAM_FIELD_USER_DATA) o->u.w.p.user_data = params->user_data;
    if (fm & UCP_WORKER_PARAM_FIELD_EVENT_FD) o->u.w.p.event_fd = params->event_fd;
    if (fm & UCP_WORKER_PARAM_FIELD_FLAGS) o->u.w.p.flags = params->flags;
    if (fm & UCP_WORKER_PARAM_FIELD_NAME) o->u.w.name = ux_dup(o, params->name);
    if (fm & UCP_WORKER_PARAM_FIELD_AM_ALIGNMENT) o->u.w.p.am_alignment = params->am_alignment;
    if (fm & UCP_WORKER_PARAM_FIELD_CLIENT_ID) o->u.w.p.client_id = params->client_id;
    pthread_mutex_lock(&ux_mu);
    *worker_p = ux_add(o);
    pthread_mutex_unlock(&ux_mu);
    ux_leave();
    return s;
}

API void ucp_worker_destroy(ucp_worker_h worker)
{
    UX_CALL();
    ux_enter(1);
    struct ux_obj *o = ux_take(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    if (l) l->worker_destroy(UREAL(o, worker));
    if (o) ux_free_obj(o);
    ux_leave();
}

API ucs_status_t ucp_worker_query(ucp_worker_h worker, ucp_worker_attr_t *attr)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *o = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    ucs_status_t s = l ? l->worker_query(UREAL(o, worker), attr) : UCS_ERR_NO_ELEM;
    if (s == UCS_OK && o && (attr->field_mask & UCP_WORKER_ATTR_FIELD_ADDRESS) && attr->address) {
        pthread_mutex_lock(&ux_mu);
        ux_keep_blob(o, 'A', attr->address, attr->address_length);
        pthread_mutex_unlock(&ux_mu);
    }
    ux_leave();
    return s;
}

/* Progress while released does nothing (the app's progress threads keep
 * spinning; they must not wait, nor touch a worker being destroyed). */
API unsigned ucp_worker_progress(ucp_worker_h worker)
{
    UX_CALL(0);
    if (ux_enter(0) < 0) return 0;
    struct ux_obj *o = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    unsigned n = l ? l->worker_progress(UREAL(o, worker)) : 0;
    ux_leave();
    return n;
}

API ucs_status_t ucp_worker_get_efd(ucp_worker_h worker, int *fd)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *o = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    ucs_status_t s = l ? l->worker_get_efd(UREAL(o, worker), fd) : UCS_ERR_NO_ELEM;
    if (s == UCS_OK && o) {  /* the app keeps the number it was first given */
        pthread_mutex_lock(&ux_mu);
        if (o->u.w.efd < 0) o->u.w.efd = o->u.w.real_efd = *fd;
        *fd = o->u.w.efd;
        pthread_mutex_unlock(&ux_mu);
    }
    ux_leave();
    return s;
}

/* Arming a released worker: the app then waits on the event fd, whose
 * stand-in the rebuild signals. */
API ucs_status_t ucp_worker_arm(ucp_worker_h worker)
{
    UX_CALL(UCS_ERR_CANCELED);
    if (ux_enter(0) < 0) return UCS_OK;
    struct ux_obj *o = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    ucs_status_t s = l ? l->worker_arm(UREAL(o, worker)) : UCS_ERR_NO_ELEM;
    ux_leave();
    return s;
}

API void ucp_worker_release_address(ucp_worker_h worker, ucp_address_t *address)
{
    UX_CALL();
    ux_enter(1);
    struct ux_obj *o = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    if (l) l->worker_release_address(UREAL(o, worker), address);
    ux_leave();
}

/* Active messages: the handler sees the app's value for the reply
 * endpoint. */
struct ux_am_tramp { ucp_am_recv_callback_t cb; void *arg; };

static void *ux_app_of_real(void *real, enum ux_kind ux_kind)
{
    if (!real || !__atomic_load_n(&ux_generation, __ATOMIC_RELAXED)) return real;
    void *app = real;
    pthread_mutex_lock(&ux_mu);
    for (int k = 0; k < ux_n_objs; k++)
        if (ux_objs[k]->kind == ux_kind && ux_objs[k]->real == real) {
            app = ux_objs[k]->app;
            break;
        }
    pthread_mutex_unlock(&ux_mu);
    return app;
}

static ucs_status_t ux_am_cb(void *arg, const void *header, size_t header_length, void *data, size_t length,
                          const ucp_am_recv_param_t *param)
{
    UX_CALL(UCS_ERR_CANCELED);
    struct ux_am_tramp *t = arg;
    ucp_am_recv_param_t p = *param;
    p.reply_ep = ux_app_of_real(p.reply_ep, K_EP);
    return t->cb(t->arg, header, header_length, data, length, &p);
}

static const uint64_t am_known = UCP_AM_HANDLER_PARAM_FIELD_ID | UCP_AM_HANDLER_PARAM_FIELD_FLAGS |
    UCP_AM_HANDLER_PARAM_FIELD_CB | UCP_AM_HANDLER_PARAM_FIELD_ARG;

/* A copy of a caller's struct is complete only when every field it sets is
 * one this library's UCX headers know (newer fields are appended). */
static ucs_status_t ux_set_am(struct ux_obj *o, void *real_worker, const ucp_am_handler_param_t *param)
{
    if (param->field_mask & ~am_known) return o->lib->worker_set_am_recv_handler(real_worker, param);
    ucp_am_handler_param_t p = *param;
    if ((p.field_mask & UCP_AM_HANDLER_PARAM_FIELD_CB) && p.cb) {
        struct ux_am_tramp *t = malloc(sizeof(*t));
        if (!t) return UCS_ERR_NO_MEMORY;
        t->cb = p.cb;
        t->arg = (p.field_mask & UCP_AM_HANDLER_PARAM_FIELD_ARG) ? p.arg : NULL;
        p.cb = ux_am_cb;
        p.arg = t;
        p.field_mask |= UCP_AM_HANDLER_PARAM_FIELD_ARG;
    }
    return o->lib->worker_set_am_recv_handler(real_worker, &p);
}

API ucs_status_t ucp_worker_set_am_recv_handler(ucp_worker_h worker, const ucp_am_handler_param_t *param)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *o = ux_look(worker, K_WORKER);
    ucs_status_t s;
    if (!o) {
        struct ux_ucpl *l = ux_lib_for(__builtin_return_address(0));
        s = l ? l->worker_set_am_recv_handler(worker, param) : UCS_ERR_NO_ELEM;
        ux_leave();
        return s;
    }
    s = ux_set_am(o, o->real, param);
    if (s == UCS_OK) {
        pthread_mutex_lock(&ux_mu);
        int i = 0;
        while (i < o->u.w.n_am && o->u.w.am[i].id != param->id) i++;
        if (i < (int)(sizeof(o->u.w.am) / sizeof(o->u.w.am[0]))) {
            o->u.w.am[i] = *param;
            if (i == o->u.w.n_am) o->u.w.n_am++;
        } else {
            o->u.w.am_overflow = 1;
        }
        pthread_mutex_unlock(&ux_mu);
    }
    ux_leave();
    return s;
}

API ucs_status_ptr_t ucp_worker_flush_nbx(ucp_worker_h worker, const ucp_request_param_t *param)
{
    UX_CALL(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    UX_NOT_RELEASING(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    ux_enter(1);
    struct ux_obj *o = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    ucs_status_ptr_t r = l ? l->worker_flush_nbx(UREAL(o, worker), param) : UCS_STATUS_PTR(UCS_ERR_NO_ELEM);
    ux_track(r, param);
    ux_leave();
    return r;
}

/* Signals ucp_worker_signal answered UCS_OK for while UCX work was held:
 * sent once it runs again, to the worker live then (the same, or the one
 * a rebuild made at the app's event fd), so an app thread waiting on the
 * event fd is woken however the capture ended. ux_mu not held. */
static void ux_deliver_signals(void)
{
    pthread_mutex_lock(&ux_mu);
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_WORKER || !o->u.w.sig_pending || !o->real) continue;
        o->u.w.sig_pending = 0;
        o->lib->worker_signal(o->real);
    }
    pthread_mutex_unlock(&ux_mu);
}

/* While UCX work is held: keep the signal for w. 1 when kept with the
 * gate still closed (ux_open_gate sends it), 0 when the gate opened
 * meanwhile (the caller signals at once; a kept one then is one extra
 * wakeup, which the app tolerates as any spurious one); -1 for a worker
 * this library did not make (a context made outside it): nothing here
 * holds or releases it, so the caller signals it at once. */
static int ux_keep_signal(void *worker)
{
    pthread_mutex_lock(&ux_mu);
    struct ux_obj *o = ux_find(worker, K_WORKER);
    if (o) o->u.w.sig_pending = 1;
    int closed = __atomic_load_n(&ux_closed, __ATOMIC_SEQ_CST) || __atomic_load_n(&ux_released, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&ux_mu);
    return o ? closed : -1;
}

API ucs_status_t ucp_worker_signal(ucp_worker_h worker)
{
    UX_CALL(UCS_ERR_CANCELED);
    int k;
    while (ux_enter(0) < 0) {
        if ((k = ux_keep_signal(worker)) > 0) return UCS_OK;
        if (k < 0) {
            struct ux_ucpl *ul = ULIB((struct ux_obj *)NULL);  /* the caller's UCX copy */
            return ul ? ul->worker_signal(worker) : UCS_ERR_NO_ELEM;
        }
    }
    struct ux_obj *o = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(o);
    ucs_status_t s = l ? l->worker_signal(UREAL(o, worker)) : UCS_ERR_NO_ELEM;
    ux_leave();
    return s;
}

/* ---- Endpoints and rkeys. --------------------------------------------- */

/* Up to max bytes at p, as many as are readable (an app's address or
 * rkey: its length is not given). */
static size_t ux_peek(void *dst, const void *p, size_t max)
{
    struct iovec l = { dst, max }, r = { (void *)p, max };
    ssize_t n = p ? process_vm_readv(getpid(), &l, 1, &r, 1, 0) : -1;
    if (n < 0 && p) {  /* a fault: read up to the end of p's page */
        size_t pg = (size_t)sysconf(_SC_PAGESIZE), room = pg - ((uintptr_t)p % pg);
        l.iov_len = r.iov_len = room < max ? room : max;
        n = process_vm_readv(getpid(), &l, 1, &r, 1, 0);
    }
    return n > 0 ? (size_t)n : 0;
}

static const uint64_t ux_ep_known = UCP_EP_PARAM_FIELD_REMOTE_ADDRESS | UCP_EP_PARAM_FIELD_ERR_HANDLING_MODE |
    UCP_EP_PARAM_FIELD_ERR_HANDLER | UCP_EP_PARAM_FIELD_USER_DATA | UCP_EP_PARAM_FIELD_SOCK_ADDR |
    UCP_EP_PARAM_FIELD_FLAGS | UCP_EP_PARAM_FIELD_CONN_REQUEST | UCP_EP_PARAM_FIELD_NAME |
    UCP_EP_PARAM_FIELD_LOCAL_SOCK_ADDR;

API ucs_status_t ucp_ep_create(ucp_worker_h worker, const ucp_ep_params_t *params, ucp_ep_h *ep_p)
{
    UX_CALL(UCS_ERR_CANCELED);
    UX_NOT_RELEASING(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *w = ux_look(worker, K_WORKER);
    struct ux_ucpl *l = ULIB(w);
    if (!l) {
        ux_leave();
        return UCS_ERR_NO_ELEM;
    }
    if (!w) {
        ucs_status_t s = l->ep_create(worker, params, ep_p);
        ux_leave();
        return s;
    }
    /* The parameters go on untouched: the caller's struct may be a newer
     * UCX's, larger than this library's. (An error handler therefore sees
     * UCX's value for the endpoint, which differs from the app's only for a
     * stand-in.) */
    struct ux_obj *o = ux_new_obj(K_EP, NULL, l, w);
    if (!o) {
        ux_leave();
        return UCS_ERR_NO_MEMORY;
    }
    ucp_ep_h real;
    ucp_ep_params_t copy;
    const ucp_ep_params_t *p = params;
    if ((params->field_mask & UCP_EP_PARAM_FIELD_REMOTE_ADDRESS) && !(params->field_mask & ~ux_ep_known)) {
        pthread_mutex_lock(&ux_mu);
        const struct ux_blob *b = ux_rebound('A', params->address);
        if (b) copy = *params, copy.address = b->cur, p = &copy;  /* a peer rebuilt since it gave this */
        pthread_mutex_unlock(&ux_mu);
    }
    ucs_status_t s = l->ep_create(w->real, p, &real);
    if (s != UCS_OK) {
        ux_cancel_obj(o);
        ux_leave();
        return s;
    }
    /* Made to a peer's address with parameters this library knows: it can
     * be made again to that peer's new address (see nvsnap_ucx_revive). */
    if ((params->field_mask & UCP_EP_PARAM_FIELD_REMOTE_ADDRESS) && !(params->field_mask & ~ux_ep_known) &&
        !(params->field_mask & (UCP_EP_PARAM_FIELD_SOCK_ADDR | UCP_EP_PARAM_FIELD_CONN_REQUEST))) {
        o->u.e.p = *params;
        o->u.e.name = (params->field_mask & UCP_EP_PARAM_FIELD_NAME) ? ux_dup(o, params->name) : NULL;
        o->u.e.addr_n = ux_peek(o->u.e.addr, params->address, sizeof(o->u.e.addr));
        o->u.e.revivable = o->u.e.addr_n >= 16;
    }
    pthread_mutex_lock(&ux_mu);
    o->real = real;
    *ep_p = ux_add(o);
    pthread_mutex_unlock(&ux_mu);
    ux_leave();
    return s;
}

API ucs_status_ptr_t ucp_ep_close_nbx(ucp_ep_h ep, const ucp_request_param_t *param)
{
    UX_CALL(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    ux_enter(1);
    struct ux_obj *o = ux_take(ep, K_EP);
    ucs_status_ptr_t r = NULL;  /* a dead one: nothing left to close */
    if (!o || !o->dead) {
        struct ux_ucpl *l = ULIB(o);
        r = l ? l->ep_close_nbx(UREAL(o, ep), param) : UCS_STATUS_PTR(UCS_ERR_NO_ELEM);
        ux_track(r, param);
    }
    if (o) ux_free_obj(o);  /* its rkeys stay: the app destroys them */
    ux_leave();
    return r;
}

/* The older form (NIXL 1.4 still calls it). */
API ucs_status_ptr_t ucp_ep_close_nb(ucp_ep_h ep, unsigned mode)
{
    UX_CALL(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    ux_enter(1);
    struct ux_obj *o = ux_take(ep, K_EP);
    ucs_status_ptr_t r = NULL;
    if (!o || !o->dead) {
        struct ux_ucpl *l = ULIB(o);
        r = l ? l->ep_close_nb(UREAL(o, ep), mode) : UCS_STATUS_PTR(UCS_ERR_NO_ELEM);
        ux_track(r, NULL);
    }
    if (o) ux_free_obj(o);
    ux_leave();
    return r;
}

API ucs_status_ptr_t ucp_ep_flush_nbx(ucp_ep_h ep, const ucp_request_param_t *param)
{
    UX_CALL(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    UX_NOT_RELEASING(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    ux_enter(1);
    struct ux_obj *o = ux_look(ep, K_EP);
    ucs_status_ptr_t r;
    if (o && o->dead) r = DEAD_PTR;
    else {
        struct ux_ucpl *l = ULIB(o);
        r = l ? l->ep_flush_nbx(UREAL(o, ep), param) : UCS_STATUS_PTR(UCS_ERR_NO_ELEM);
        ux_track(r, param);
    }
    ux_leave();
    return r;
}

API ucs_status_t ucp_ep_evaluate_perf(ucp_ep_h ep, const ucp_ep_evaluate_perf_param_t *param,
                                      ucp_ep_evaluate_perf_attr_t *attr)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *o = ux_look(ep, K_EP);
    ucs_status_t s;
    if (o && o->dead) s = UCS_ERR_CONNECTION_RESET;
    else {
        struct ux_ucpl *l = ULIB(o);
        s = l ? l->ep_evaluate_perf(UREAL(o, ep), param, attr) : UCS_ERR_NO_ELEM;
    }
    ux_leave();
    return s;
}

/* How much of a packed rkey is kept to match a peer's map against at the
 * remap. Its length is not given at the unpack, and UCX packs a key per
 * memory domain (each NIC, CUDA IPC, ...): 320 bytes and more on a node with
 * several NICs. A peer's key is matched whole, so a fixed short prefix would
 * leave every longer rkey dead after the remap. */
#define UX_RKEY_MAX 4096

static const void *ux_rebound_rkey(const void *buf)
{
    if (!__atomic_load_n(&ux_n_rb, __ATOMIC_RELAXED)) return buf;
    pthread_mutex_lock(&ux_mu);
    const struct ux_blob *b = ux_rebound('R', buf);
    /* Read under the lock: b is in ux_rb, which a rebind may realloc once
     * it is free. What cur points at is never freed (see rebind_line). */
    const void *cur = b ? b->cur : buf;
    pthread_mutex_unlock(&ux_mu);
    return cur;
}

API ucs_status_t ucp_ep_rkey_unpack(ucp_ep_h ep, const void *rkey_buffer, ucp_rkey_h *rkey_p)
{
    UX_CALL(UCS_ERR_CANCELED);
    UX_NOT_RELEASING(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *e = ux_look(ep, K_EP);
    struct ux_ucpl *l = ULIB(e);
    ucs_status_t s;
    struct ux_obj *o = NULL;
    if (e && e->dead) s = UCS_ERR_CONNECTION_RESET;
    else if (!l) s = UCS_ERR_NO_ELEM;
    else if (e && !(o = ux_new_obj(K_RKEY, NULL, l, e))) s = UCS_ERR_NO_MEMORY;
    else if ((s = l->ep_rkey_unpack(UREAL(e, ep), ux_rebound_rkey(rkey_buffer), rkey_p)) == UCS_OK && o) {
        o->real = *rkey_p;
        unsigned char *kb = malloc(UX_RKEY_MAX);
        size_t kn = kb ? ux_peek(kb, rkey_buffer, UX_RKEY_MAX) : 0;
        if (!kb) o->incomplete = 1;
        unsigned char *kt = kn ? realloc(kb, kn) : NULL;
        if (!kn) free(kb);
        o->u.k.buf = kn && !kt ? kb : kt;
        o->u.k.buf_n = kn;
        pthread_mutex_lock(&ux_mu);
        *rkey_p = ux_add(o);
        pthread_mutex_unlock(&ux_mu);
    } else ux_cancel_obj(o);
    ux_leave();
    return s;
}

API void ucp_rkey_destroy(ucp_rkey_h rkey)
{
    UX_CALL();
    ux_enter(1);
    struct ux_obj *o = ux_take(rkey, K_RKEY);
    if (!o || !o->dead) {
        struct ux_ucpl *l = ULIB(o);
        if (l) l->rkey_destroy(UREAL(o, rkey));
    }
    if (o) ux_free_obj(o);
    ux_leave();
}

/* ---- Memory. ---------------------------------------------------------- */

static const uint64_t ux_mem_known = UCP_MEM_MAP_PARAM_FIELD_ADDRESS | UCP_MEM_MAP_PARAM_FIELD_LENGTH |
    UCP_MEM_MAP_PARAM_FIELD_FLAGS | UCP_MEM_MAP_PARAM_FIELD_PROT | UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE |
    UCP_MEM_MAP_PARAM_FIELD_EXPORTED_MEMH_BUFFER;

API ucs_status_t ucp_mem_map(ucp_context_h context, const ucp_mem_map_params_t *params, ucp_mem_h *memh_p)
{
    UX_CALL(UCS_ERR_CANCELED);
    UX_NOT_RELEASING(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *c = ux_look(context, K_CTX);
    struct ux_ucpl *l = ULIB(c);
    if (!l) {
        ux_leave();
        return UCS_ERR_NO_ELEM;
    }
    struct ux_obj *o = c ? ux_new_obj(K_MEMH, NULL, l, c) : NULL;
    if (c && !o) {
        ux_leave();
        return UCS_ERR_NO_MEMORY;
    }
    ucs_status_t s = l->mem_map(UREAL(c, context), params, memh_p);
    if (s != UCS_OK || !c) {
        ux_cancel_obj(o);
        ux_leave();
        return s;
    }
    o->real = *memh_p;
    uint64_t fm = params->field_mask;
    o->u.m.p.field_mask = fm & ux_mem_known & ~UCP_MEM_MAP_PARAM_FIELD_EXPORTED_MEMH_BUFFER;
    if (fm & UCP_MEM_MAP_PARAM_FIELD_ADDRESS) o->u.m.p.address = params->address;
    if (fm & UCP_MEM_MAP_PARAM_FIELD_LENGTH) o->u.m.p.length = params->length;
    if (fm & UCP_MEM_MAP_PARAM_FIELD_FLAGS) o->u.m.p.flags = params->flags;
    if (fm & UCP_MEM_MAP_PARAM_FIELD_PROT) o->u.m.p.prot = params->prot;
    if (fm & UCP_MEM_MAP_PARAM_FIELD_MEMORY_TYPE) o->u.m.p.memory_type = params->memory_type;
    o->u.m.unremappable = (fm & ~ux_mem_known) || (fm & UCP_MEM_MAP_PARAM_FIELD_EXPORTED_MEMH_BUFFER) ||
                          !(fm & UCP_MEM_MAP_PARAM_FIELD_ADDRESS) || !params->address ||
                          ((fm & UCP_MEM_MAP_PARAM_FIELD_FLAGS) && (params->flags & UCP_MEM_MAP_ALLOCATE));
    pthread_mutex_lock(&ux_mu);
    *memh_p = ux_add(o);
    pthread_mutex_unlock(&ux_mu);
    ux_leave();
    return s;
}

API ucs_status_t ucp_mem_unmap(ucp_context_h context, ucp_mem_h memh)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *c = ux_look(context, K_CTX), *o = ux_take(memh, K_MEMH);
    struct ux_ucpl *l = ULIB(c);
    ucs_status_t s = l ? l->mem_unmap(UREAL(c, context), UREAL(o, memh)) : UCS_ERR_NO_ELEM;
    if (o) ux_free_obj(o);
    ux_leave();
    return s;
}

API ucs_status_t ucp_mem_query(const ucp_mem_h memh, ucp_mem_attr_t *attr)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *o = ux_look(memh, K_MEMH);
    struct ux_ucpl *l = ULIB(o);
    ucs_status_t s = l ? l->mem_query(UREAL(o, memh), attr) : UCS_ERR_NO_ELEM;
    ux_leave();
    return s;
}

API ucs_status_t ucp_rkey_pack(ucp_context_h context, ucp_mem_h memh, void **rkey_buffer_p, size_t *size_p)
{
    UX_CALL(UCS_ERR_CANCELED);
    ux_enter(1);
    struct ux_obj *c = ux_look(context, K_CTX), *o = ux_look(memh, K_MEMH);
    struct ux_ucpl *l = ULIB(c);
    ucs_status_t s = l ? l->rkey_pack(UREAL(c, context), UREAL(o, memh), rkey_buffer_p, size_p) : UCS_ERR_NO_ELEM;
    if (s == UCS_OK && o) {
        pthread_mutex_lock(&ux_mu);
        ux_keep_blob(o, 'R', *rkey_buffer_p, *size_p);
        pthread_mutex_unlock(&ux_mu);
    }
    ux_leave();
    return s;
}

/* ---- Data and requests. ------------------------------------------------ */

/* param with its memh mapped, in *copy when it changes; NULL (for a
 * param) when it cannot be copied whole. */
static const ucp_request_param_t *ux_map_param(const ucp_request_param_t *param, ucp_request_param_t *copy,
                                               const void *ra, const char *fn)
{
    if (!param || !(param->op_attr_mask & UCP_OP_ATTR_FIELD_MEMH) || !ux_generation) return param;
    struct ux_obj *m = ux_held_by((ux_look)(param->memh, K_MEMH), ra, fn);
    if (!m) return param;
    if (param->op_attr_mask & 0xfe00) return NULL;  /* fields (bits 9-15) this library does not know: see callers */
    *copy = *param;
    copy->memh = m->real;
    return copy;
}

API ucs_status_ptr_t ucp_put_nbx(ucp_ep_h ep, const void *buffer, size_t count, uint64_t remote_addr,
                                 ucp_rkey_h rkey, const ucp_request_param_t *param)
{
    UX_CALL(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    UX_NOT_RELEASING(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    ux_enter(1);
    struct ux_obj *e = ux_look(ep, K_EP), *k = ux_look(rkey, K_RKEY);
    ucs_status_ptr_t r;
    ucp_request_param_t copy;
    if ((e && e->dead) || (k && k->dead)) r = DEAD_PTR;
    else {
        struct ux_ucpl *l = ULIB(e);
        const ucp_request_param_t *mp = ux_map_param(param, &copy, __builtin_return_address(0), __func__);
        r = param && !mp ? UCS_STATUS_PTR(UCS_ERR_UNSUPPORTED) : l ? l->put_nbx(UREAL(e, ep), buffer, count, remote_addr, UREAL(k, rkey), mp)
              : UCS_STATUS_PTR(UCS_ERR_NO_ELEM);
        ux_track(r, param);
    }
    ux_leave();
    return r;
}

API ucs_status_ptr_t ucp_get_nbx(ucp_ep_h ep, void *buffer, size_t count, uint64_t remote_addr, ucp_rkey_h rkey,
                                 const ucp_request_param_t *param)
{
    UX_CALL(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    UX_NOT_RELEASING(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    ux_enter(1);
    struct ux_obj *e = ux_look(ep, K_EP), *k = ux_look(rkey, K_RKEY);
    ucs_status_ptr_t r;
    ucp_request_param_t copy;
    if ((e && e->dead) || (k && k->dead)) r = DEAD_PTR;
    else {
        struct ux_ucpl *l = ULIB(e);
        const ucp_request_param_t *mp = ux_map_param(param, &copy, __builtin_return_address(0), __func__);
        r = param && !mp ? UCS_STATUS_PTR(UCS_ERR_UNSUPPORTED) : l ? l->get_nbx(UREAL(e, ep), buffer, count, remote_addr, UREAL(k, rkey), mp)
              : UCS_STATUS_PTR(UCS_ERR_NO_ELEM);
        ux_track(r, param);
    }
    ux_leave();
    return r;
}

API ucs_status_ptr_t ucp_am_send_nbx(ucp_ep_h ep, unsigned id, const void *header, size_t header_length,
                                     const void *buffer, size_t count, const ucp_request_param_t *param)
{
    UX_CALL(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    UX_NOT_RELEASING(UCS_STATUS_PTR(UCS_ERR_CANCELED));
    ux_enter(1);
    struct ux_obj *e = ux_look(ep, K_EP);
    ucs_status_ptr_t r;
    ucp_request_param_t copy;
    if (e && e->dead) r = DEAD_PTR;
    else {
        struct ux_ucpl *l = ULIB(e);
        const ucp_request_param_t *mp = ux_map_param(param, &copy, __builtin_return_address(0), __func__);
        r = param && !mp ? UCS_STATUS_PTR(UCS_ERR_UNSUPPORTED) : l ? l->am_send_nbx(UREAL(e, ep), id, header, header_length, buffer, count, mp)
              : UCS_STATUS_PTR(UCS_ERR_NO_ELEM);
        ux_track(r, param);
    }
    ux_leave();
    return r;
}

/* While released, a request's worker is gone: it can never complete, so
 * its status is cancelled. UCX is not asked: the request may be one UCX
 * freed with the worker. */
API ucs_status_t ucp_request_check_status(void *request)
{
    UX_CALL(UCS_ERR_CANCELED);
    if (ux_enter_nowait() < 0) return UCS_ERR_CANCELED;
    struct ux_ucpl *l = ux_lib_for(__builtin_return_address(0));
    ucs_status_t s = l ? l->request_check_status(request) : UCS_ERR_NO_ELEM;
    ux_leave_req();
    return s;
}

/* While released there is no UCX request to free (see ux_enter_nowait):
 * nothing is done, and the count of requests the app holds stays. */
API void ucp_request_free(void *request)
{
    UX_CALL();
    if (ux_enter_nowait() < 0) return;
    struct ux_ucpl *l = ux_lib_for(__builtin_return_address(0));
    if (l) l->request_free(request);
    __atomic_sub_fetch(&ux_outstanding, 1, __ATOMIC_SEQ_CST);
    ux_leave_req();
}

/* Through the gate, as every call that reaches a worker: with UCX work
 * held it waits (a cancel the drain needs then lets the quiesce end as
 * busy, and runs). One that waited across a release does nothing: the
 * request went with the worker it was made on, and passing it to the
 * rebuilt one would reach freed memory. UCX's cancel is best effort (a
 * request may complete normally instead), so dropping it is within what
 * the app must handle; holding it for after the rebuild is not possible. */
API void ucp_request_cancel(ucp_worker_h worker, void *request)
{
    UX_CALL();
    unsigned gen = __atomic_load_n(&ux_generation, __ATOMIC_SEQ_CST);
    int released = __atomic_load_n(&ux_released, __ATOMIC_SEQ_CST) && !ux_driving;
    ux_enter(1);
    if (!released && gen == __atomic_load_n(&ux_generation, __ATOMIC_SEQ_CST)) {
        struct ux_obj *o = ux_look(worker, K_WORKER);
        struct ux_ucpl *l = ULIB(o);
        if (l && (!o || o->real)) l->request_cancel(UREAL(o, worker), request);
    }
    ux_leave();
}

#undef UX_CALL

/* ---- Release and rebuild. ---------------------------------------------- */

/* The objects the audit looks at (see ux_note_holder): each holder, and
 * what it needs (DT_NEEDED), transitively, matched to loaded objects by
 * soname or file name. Tables full: every object. */
struct ux_scope {
    const void *in[256];  /* dlpi_phdr of each object in scope */
    int n_in;
    char *need[512];      /* the needed names of those */
    int n_need;
    int all, grew;
};

/* A dynamic entry's address: glibc has relocated most objects' entries,
 * not every one (the vDSO's); an address below the load base is not. */
static const void *ux_dyn_ptr(const struct dl_phdr_info *info, ElfW(Addr) v)
{
    return (const void *)(v < info->dlpi_addr ? v + info->dlpi_addr : v);
}

static const ElfW(Dyn) *ux_dynamic(const struct dl_phdr_info *info)
{
    for (int i = 0; i < info->dlpi_phnum; i++)
        if (info->dlpi_phdr[i].p_type == PT_DYNAMIC) return (const void *)(info->dlpi_addr + info->dlpi_phdr[i].p_vaddr);
    return NULL;
}

static int ux_in_scope(const struct ux_scope *sc, const struct dl_phdr_info *info)
{
    for (int i = 0; i < sc->n_in; i++)
        if (sc->in[i] == info->dlpi_phdr) return 1;
    return 0;
}

static int ux_scope_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ux_scope *sc = arg;
    (void)size;
    if (sc->all || ux_in_scope(sc, info)) return 0;
    const ElfW(Dyn) *dyn = ux_dynamic(info);
    const char *strtab = NULL, *soname = NULL;
    if (dyn)
        for (const ElfW(Dyn) *d = dyn; d->d_tag != DT_NULL; d++)
            if (d->d_tag == DT_STRTAB) strtab = ux_dyn_ptr(info, d->d_un.d_ptr);
    if (dyn && strtab)
        for (const ElfW(Dyn) *d = dyn; d->d_tag != DT_NULL; d++)
            if (d->d_tag == DT_SONAME) soname = strtab + d->d_un.d_val;
    const char *base = strrchr(info->dlpi_name, '/');
    base = base ? base + 1 : info->dlpi_name;
    int in = 0;
    struct ux_span sp = ux_obj_span(info);
    int nh = __atomic_load_n(&ux_n_holders, __ATOMIC_ACQUIRE);
    for (int i = 0; !in && i < nh; i++) in = ux_holders[i].lo >= sp.lo && ux_holders[i].lo < sp.hi;
    for (int i = 0; !in && i < sc->n_need; i++)
        in = (soname && !strcmp(soname, sc->need[i])) || (base[0] && !strcmp(base, sc->need[i]));
    if (!in) return 0;
    if (sc->n_in == (int)(sizeof(sc->in) / sizeof(sc->in[0]))) {
        sc->all = 1;
        return 1;
    }
    sc->in[sc->n_in++] = info->dlpi_phdr;
    sc->grew = 1;
    if (!dyn || !strtab) return 0;
    for (const ElfW(Dyn) *d = dyn; d->d_tag != DT_NULL; d++) {
        if (d->d_tag != DT_NEEDED) continue;
        const char *nm = strtab + d->d_un.d_val;
        int have = 0;
        for (int i = 0; !have && i < sc->n_need; i++) have = !strcmp(sc->need[i], nm);
        if (have) continue;
        if (sc->n_need == (int)(sizeof(sc->need) / sizeof(sc->need[0])) || !(sc->need[sc->n_need] = strdup(nm))) {
            sc->all = 1;
            return 1;
        }
        sc->n_need++;
    }
    return 0;
}

/* A loaded object in scope importing a ucp_* call outside handled[]: its
 * name in bad, the call in sym. */
struct ux_audit { const struct ux_scope *sc; char bad[256], sym[96]; };

static int ux_handled_name(const char *s)
{
    for (size_t i = 0; i < sizeof(ux_handled) / sizeof(ux_handled[0]); i++)
        if (!strcmp(s, ux_handled[i])) return 1;
    return 0;
}

/* The first ucp_* call the object imports (an undefined symbol one of its
 * relocations names) for which want(name, arg) is nonzero, or NULL. */
static const char *ux_find_import(const struct dl_phdr_info *info, int (*want)(const char *, const void *),
                                  const void *arg)
{
    const ElfW(Dyn) *dyn = ux_dynamic(info);
    if (!dyn) return NULL;
    const ElfW(Sym) *symtab = NULL;
    const char *strtab = NULL;
    const char *rel[2] = { NULL, NULL };
    size_t relsz[2] = { 0, 0 }, relent = sizeof(ElfW(Rela));
    int rela = 1;
    for (const ElfW(Dyn) *d = dyn; d->d_tag != DT_NULL; d++) {
        switch (d->d_tag) {
        case DT_SYMTAB: symtab = ux_dyn_ptr(info, d->d_un.d_ptr); break;
        case DT_STRTAB: strtab = ux_dyn_ptr(info, d->d_un.d_ptr); break;
        case DT_JMPREL: rel[0] = ux_dyn_ptr(info, d->d_un.d_ptr); break;
        case DT_PLTRELSZ: relsz[0] = d->d_un.d_val; break;
        case DT_PLTREL: rela = d->d_un.d_val == DT_RELA; break;
        case DT_RELA: rel[1] = ux_dyn_ptr(info, d->d_un.d_ptr); break;
        case DT_RELASZ: relsz[1] = d->d_un.d_val; break;
        case DT_REL: rel[1] = ux_dyn_ptr(info, d->d_un.d_ptr); rela = 0; break;
        case DT_RELSZ: relsz[1] = d->d_un.d_val; break;
        }
    }
    if (!symtab || !strtab) return NULL;
    if (!rela) relent = sizeof(ElfW(Rel));
    for (int t = 0; t < 2; t++)
        for (size_t off = 0; rel[t] && off + relent <= relsz[t]; off += relent) {
            ElfW(Xword) info_ = rela ? ((const ElfW(Rela) *)(rel[t] + off))->r_info
                                     : ((const ElfW(Rel) *)(rel[t] + off))->r_info;
            size_t si = ELF64_R_SYM(info_);
            if (!si) continue;
            const ElfW(Sym) *s = &symtab[si];
            const char *name = strtab + s->st_name;
            if (s->st_shndx != SHN_UNDEF || strncmp(name, "ucp_", 4) || !want(name, arg)) continue;
            return name;
        }
    return NULL;
}

static int ux_unhandled_name(const char *s, const void *arg) { (void)arg; return !ux_handled_name(s); }
static int ux_same_name(const char *s, const void *arg) { return !strcmp(s, arg); }

/* Does the object import the call name (a ucp_* one)? */
static int ux_imports(const struct dl_phdr_info *info, const char *name)
{
    return !strncmp(name, "ucp_", 4) && ux_find_import(info, ux_same_name, name);
}

static int ux_audit_cb(struct dl_phdr_info *info, size_t size, void *arg)
{
    struct ux_audit *a = arg;
    (void)size;
    if (!a->sc->all && !ux_in_scope(a->sc, info)) return 0;
    const char *name = ux_find_import(info, ux_unhandled_name, NULL);
    if (!name) return 0;
    snprintf(a->bad, sizeof(a->bad), "%s", info->dlpi_name[0] ? info->dlpi_name : "the program");
    snprintf(a->sym, sizeof(a->sym), "%s", name);
    return 1;
}

/* An object that can hold a handle this library maps imports a ucp_* call
 * it does not handle: its name in a->bad, the call in a->sym. */
static void ux_audit_holders(struct ux_audit *a)
{
    struct ux_scope sc;  /* 6 KiB, on the control thread's stack */
    memset(&sc, 0, sizeof(sc));
    sc.all = __atomic_load_n(&ux_holders_unknown, __ATOMIC_ACQUIRE);
    do {
        sc.grew = 0;
        dl_iterate_phdr(ux_scope_cb, &sc);
    } while (sc.grew && !sc.all);
    a->sc = &sc;
    dl_iterate_phdr(ux_audit_cb, a);
    for (int i = 0; i < sc.n_need; i++) free(sc.need[i]);
}

/* ux_mu held: why the objects recorded cannot be released and made again, or
 * NULL. */
static const char *ux_unreleasable(char *why, size_t n)
{
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_CONFIG && o->incomplete)
            return "out of memory recording UCX rebuild data";
        if (o->kind == K_CTX && o->u.c.unknown_bits)
            return snprintf(why, n, "a UCX context made by %s set ucp_params_t field_mask bits %#llx, which this "
                            "library cannot give UCX again", o->u.c.maker, (unsigned long long)o->u.c.unknown_bits), why;
        if (o->kind == K_CTX && o->u.c.config_unseen)
            return snprintf(why, n, "a UCX context made by %s was given a config this library did not see read, so "
                            "it cannot read it again", o->u.c.maker), why;
        if (o->kind == K_WORKER && o->u.w.unknown_bits)
            return snprintf(why, n, "a UCX worker was made with ucp_worker_params_t field_mask bits %#llx, which "
                            "this library cannot give UCX again", (unsigned long long)o->u.w.unknown_bits), why;
        if (o->kind == K_WORKER && o->u.w.am_overflow)
            return snprintf(why, n, "a UCX worker has more active-message handlers than this library keeps (%d)",
                            (int)(sizeof(o->u.w.am) / sizeof(o->u.w.am[0]))), why;
        if (o->kind == K_WORKER && (o->u.w.p.field_mask & UCP_WORKER_PARAM_FIELD_EVENT_FD))
            return snprintf(why, n, "a UCX worker reports to the app's own event fd"), why;
        if (o->kind == K_MEMH && o->u.m.unremappable)
            return snprintf(why, n, "UCX memory was mapped with ALLOCATE, from an exported handle, or with "
                            "parameters this library cannot map again at its address"), why;
    }
    return NULL;
}

static double ux_now(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

/* Wait until no call is inside UCX and the app has freed every request it
 * was given, keeping the workers progressing. The progress runs without
 * ux_mu and with ux_driving set: UCX calls the app's completion callbacks
 * from it, on this thread, and those may call UCX again (ux_look takes
 * ux_mu; ux_enter would wait for the gate). Each worker is looked up under
 * ux_mu just before its progress, as such a call may add or remove
 * objects. A callback that keeps sending keeps a request outstanding: the
 * deadline ends that as busy.
 *
 * A worker is looked up only once no other call is inside UCX. Another
 * thread inside may be destroying it (ucp_worker_destroy takes the record,
 * then frees the worker), so a worker read before that check could be
 * freed before its progress. After the check, with the gate closed, no
 * other thread can enter (ux_enter counts itself before it looks at the
 * gate), so the worker read stays alive through its progress. Only this
 * thread's own callbacks can then change the records, and each worker is
 * read again after them. */
static int ux_drain(double deadline)
{
    while (__atomic_load_n(&ux_inflight, __ATOMIC_SEQ_CST) || __atomic_load_n(&ux_outstanding, __ATOMIC_SEQ_CST) > 0) {
        if (ux_now() > deadline) return -1;
        for (int k = 0;; k++) {
            if (__atomic_load_n(&ux_inflight, __ATOMIC_SEQ_CST)) break;  /* another thread is inside UCX */
            pthread_mutex_lock(&ux_mu);
            while (k < ux_n_objs && (ux_objs[k]->kind != K_WORKER || !ux_objs[k]->real)) k++;
            struct ux_ucpl *l = k < ux_n_objs ? ux_objs[k]->lib : NULL;
            void *w = k < ux_n_objs ? ux_objs[k]->real : NULL;
            pthread_mutex_unlock(&ux_mu);
            if (!w) break;
            ux_driving = 1;
            l->worker_progress(w);
            ux_driving = 0;
        }
        usleep(200);
    }
    return 0;
}

/* The event fd number a destroyed worker leaves: UCX closes it at
 * destroy, so an eventfd takes the number at once (see close below). */
static __thread int ux_keep_fd = -1, ux_keep_with = -1, ux_keep_status;

/* The app's epoll entries on a worker's event fd. The number stays across
 * a release and a rebuild (a stand-in eventfd holds it while released),
 * but an epoll entry belongs to the file the number had when it was added:
 * when that file goes, its entries go with it. So the entries on the file
 * at the number are read just before the file is replaced and added again
 * on its successor: at the release (UCX's file, then the stand-in) and at
 * the rebuild (the stand-in, then UCX's new file).
 *
 * They are read from /proc (each epoll set's fdinfo), not recorded from
 * calls: an app may call epoll_ctl as a system call, as Go's runtime does,
 * which no hook in this library sees, and a restore re-creates the entries
 * through CRIU's own calls. kcmp(KCMP_EPOLL_TFD) tells an entry on the file
 * at the number from one left for another file that had the number; where
 * the kernel refuses kcmp, the entries cannot be known (a number is not an
 * identity): the release refuses, and a rebuild fails. */
/* Free a list of entries, closing the library's dups of the sets (each
 * once: shim_fd_close, gpushare.c). */
static void ux_epreg_free(struct ux_epreg *e, int n)
{
    for (int i = 0; e && i < n; i++) shim_fd_close(&e[i].own);
    free(e);
}

static int ux_is_epoll(int fd)
{
    char p[sizeof(GPUSHARE_PROC_SELF "/fd/-2147483648")], l[64];
    snprintf(p, sizeof(p), GPUSHARE_PROC_SELF "/fd/%d", fd);
    ssize_t k = readlink(p, l, sizeof(l) - 1);
    if (k < 0) return -1;
    l[k] = 0;
    return !strcmp(l, "anon_inode:[eventpoll]");
}

/* ux_mu held. The preceding scan and other workers may still hold
 * epoll sets. Their dups are never candidates for another scan. */
static int ux_saved_set(int fd)
{
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_WORKER) continue;
        for (int j = 0; j < o->u.w.n_epr; j++)
            if (o->u.w.epr[j].own == fd) return 1;
    }
    return 0;
}

/* Collect the candidates before retaining any dups: /proc/self/fd can
 * return those dups on a later read of the same directory. */
static int ux_epoll_sets(int **sets, int *n)
{
    *sets = NULL;
    *n = 0;
    DIR *d = opendir(GPUSHARE_PROC_SELF "/fd");
    if (!d) return -1;
    int cap = 0, err = 0;
    for (;;) {
        errno = 0;
        struct dirent *e = readdir(d);
        if (!e) {
            err = errno;
            break;
        }
        if (e->d_name[0] == '.') continue;
        int epfd = atoi(e->d_name);
        if (epfd == dirfd(d)) continue;
        int ep = ux_is_epoll(epfd);
        if (ep < 0) {
            if (errno == ENOENT || errno == EBADF) continue;  /* closed meanwhile */
            err = errno;
            break;
        }
        if (!ep || ux_saved_set(epfd)) continue;
        if (*n == cap) {
            cap = cap ? 2 * cap : 4;
            int *v = realloc(*sets, cap * sizeof(*v));
            if (!v) {
                err = ENOMEM;
                break;
            }
            *sets = v;
        }
        (*sets)[(*n)++] = epfd;
    }
    closedir(d);
    if (!err) return 0;
    free(*sets);
    *sets = NULL;
    *n = 0;
    errno = err;
    return -1;
}

/* The entries on the file now at fd, in every candidate epoll set,
 * in *out (malloc'ed; *n of them). -1 (errno set) when /proc cannot be
 * read or kcmp is refused (*kcmp set): the entries cannot be known. */
static int ux_epoll_entries(int fd, const int *sets, int ns, struct ux_epreg **out, int *n, int *kcmp)
{
    *out = NULL;
    *n = 0;
    int cap = 0, err = 0;
    pid_t me = getpid();
    for (int i = 0; i < ns; i++) {
        int epfd = sets[i];
        if (epfd == fd) continue;
        /* The library's own dup of whatever is at epfd now; everything
         * below reads and acts on the dup, never on the app's number. If
         * the app replaced epfd meanwhile, the dup is the app's new file,
         * which is checked as it is: no entry on fd's file, nothing done. */
        int own = fcntl(epfd, F_DUPFD_CLOEXEC, 3);
        if (own < 0) {
            if (errno == EBADF) continue;  /* closed meanwhile */
            err = errno;
            break;
        }
        char p[sizeof(GPUSHARE_PROC_SELF "/fdinfo/-2147483648")], line[256];
        struct stat tst;
        int listed = 0;
        snprintf(p, sizeof(p), GPUSHARE_PROC_SELF "/fdinfo/%d", own);
        int is_ep = ux_is_epoll(own);
        FILE *f = is_ep > 0 && !fstat(fd, &tst) ? fopen(p, "re") : NULL;
        if (!f) {
            int fe = errno;
            close(own);
            if (!is_ep) continue;  /* not a set now */
            err = fe;
            break;
        }
        unsigned toff = 0;  /* entries for the number fd seen so far in this set */
        while (fgets(line, sizeof(line), f)) {
            int tfd;
            unsigned events;
            unsigned long long data, ino = 0;
            if (sscanf(line, "tfd: %d events: %x data: %llx", &tfd, &events, &data) != 3 || tfd != fd) continue;
            const char *ip = strstr(line, " ino:");
            if (ip && sscanf(ip, " ino:%llx", &ino) == 1 && ino != (unsigned long long)tst.st_ino) {
                toff++;
                continue;  /* another inode's entry at the number */
            }
            struct kcmp_epoll_slot slot = { (unsigned)own, (unsigned)tfd, toff++ };
            long same = syscall(SYS_kcmp, me, me, KCMP_EPOLL_TFD, fd, (unsigned long)&slot);
            if (same > 0) continue;  /* another file's, left from when it had the number */
            if (same < 0 && (errno == ENOENT || errno == EBADF)) continue;  /* removed or closed meanwhile */
            if (same < 0) {
                err = errno;
                *kcmp = 1;
                break;
            }
            if (*n == cap) {
                cap = cap ? 2 * cap : 4;
                struct ux_epreg *t = realloc(*out, cap * sizeof(*t));
                if (!t) {
                    err = ENOMEM;
                    break;
                }
                *out = t;
            }
            /* Each entry holds a dup of its own: the first takes own. */
            int mine = listed ? fcntl(own, F_DUPFD_CLOEXEC, 3) : own;
            if (mine < 0) {
                err = errno;
                break;
            }
            listed = 1;
            (*out)[(*n)++] = (struct ux_epreg){ epfd, mine, fd, { .events = events, .data.u64 = data } };
        }
        if (!err && ferror(f)) err = errno ? errno : EIO;
        fclose(f);
        if (!listed) close(own);
        if (err) break;
    }
    if (err) {
        ux_epreg_free(*out, *n);
        *out = NULL;
        *n = 0;
        errno = err;
        return -1;
    }
    return 0;
}

/* The entries on the files now at each of fds[0..nf), as above, in one list. */
static int ux_epoll_entries_of(const int *fds, int nf, struct ux_epreg **out, int *n, int *kcmp)
{
    *out = NULL;
    *n = 0;
    int *sets, ns, err;
    if (ux_epoll_sets(&sets, &ns) < 0) return -1;
    for (int i = 0; i < nf; i++) {
        struct ux_epreg *e, *t = NULL;
        int k;
        if (ux_epoll_entries(fds[i], sets, ns, &e, &k, kcmp) < 0) goto fail;
        if (k && !(t = realloc(*out, (*n + k) * sizeof(*t)))) {
            ux_epreg_free(e, k);
            errno = ENOMEM;
            goto fail;
        }
        if (k) memcpy((*out = t) + *n, e, k * sizeof(*e)), *n += k;
        free(e);  /* the dups moved to *out */
    }
    free(sets);
    return 0;
fail:
    err = errno;
    free(sets);
    ux_epreg_free(*out, *n);
    *out = NULL;
    *n = 0;
    errno = err;
    return -1;
}

/* Whether a thread other than the keeper has a file table of its own
 * (unshare(CLONE_FILES), close_range(CLOSE_RANGE_UNSHARE)): 0 none, 1 one
 * has, -1 (errno set) when /proc or kcmp(KCMP_FILES) cannot tell (*where
 * names the check). Dups and epoll sets in such a table are out
 * of /proc/self/fd's sight and of dup2's reach. */
static int ux_private_tables(const char **where)
{
    *where = "/proc/self/task";
    DIR *d = opendir(GPUSHARE_PROC_SELF "/task");
    if (!d) return -1;
    pid_t me = getpid(), kt = __atomic_load_n(&keep_tid, __ATOMIC_SEQ_CST);
    int r = 0;
    while (!r) {
        errno = 0;
        struct dirent *e = readdir(d);
        if (!e) {
            if (errno) r = -1;
            break;
        }
        pid_t t = (pid_t)atoi(e->d_name);
        if (t <= 0 || t == me || t == kt) continue;
        long same = syscall(SYS_kcmp, me, t, KCMP_FILES, 0, 0);
        if (same < 0 && errno == ESRCH) continue;  /* exited meanwhile */
        if (same < 0) *where = "kcmp(KCMP_FILES)", r = -1;
        else if (same) r = 1;
    }
    int e = errno;
    closedir(d);
    errno = e;
    return r;
}

/* The app's other numbers for fd's file, except skip (UCX's own or
 * the stand-in). An app dup would be left on a file nothing signals.
 * Refuse a private table (EXDEV) or an incomplete listing rather than
 * assume there are no dups. On failure *where names the failed check. */
static int ux_fd_aliases(int fd, int skip, int **out, int *n, const char **where)
{
    *out = NULL;
    *n = 0;
    int p = ux_private_tables(where);
    if (p) {
        if (p > 0) errno = EXDEV;
        return -1;
    }
    *where = "/proc/self/fd";
    DIR *d = opendir(GPUSHARE_PROC_SELF "/fd");
    if (!d) return -1;
    int cap = 0, err = 0;
    pid_t me = getpid();
    for (;;) {
        errno = 0;
        struct dirent *e = readdir(d);
        if (!e) {
            err = errno;
            break;
        }
        if (e->d_name[0] == '.') continue;
        int k = atoi(e->d_name);
        if (k == fd || k == skip || k == dirfd(d)) continue;
        long same = syscall(SYS_kcmp, me, me, KCMP_FILE, fd, k);
        if (same < 0 && errno == EBADF) continue;  /* closed meanwhile */
        if (same < 0) {
            err = errno;
            *where = "kcmp(KCMP_FILE)";
            break;
        }
        if (same) continue;
        if (*n == cap) {
            int *t = realloc(*out, (cap = cap ? 2 * cap : 4) * sizeof(*t));
            if (!t) {
                err = ENOMEM;
                break;
            }
            *out = t;
        }
        (*out)[(*n)++] = k;
    }
    closedir(d);
    if (err) {
        free(*out);
        *out = NULL;
        *n = 0;
        errno = err;
        return -1;
    }
    return 0;
}

/* Whether a and b are one open file: 1 yes, 0 no, -1 (errno set) when it
 * cannot be proven (kcmp refused, either closed). */
static int ux_same_file(int a, int b)
{
    pid_t me = getpid();
    long r = syscall(SYS_kcmp, me, me, KCMP_FILE, a, b);
    return r < 0 ? -1 : r == 0;
}

/* efd and its aliases, in one malloc'ed list of 1 + n_alias. */
static int *ux_efd_numbers(int efd, const int *alias, int n_alias)
{
    int *v = malloc((1 + n_alias) * sizeof(*v));
    if (!v) return NULL;
    v[0] = efd;
    if (n_alias) memcpy(v + 1, alias, n_alias * sizeof(*v));
    return v;
}

/* The file at from, at the app's number to, with the close-on-exec flag
 * the number has (dup2 clears it: a later exec would inherit the file).
 * -1 (errno set) when to is not open: nothing is put at a number the app
 * does not hold. */
static int ux_dup2_keep_flags(int from, int to)
{
    int fl = fcntl(to, F_GETFD);
    if (fl < 0 || dup2(from, to) < 0) return -1;
    return fcntl(to, F_SETFD, fl);
}

/* Forget the app's epoll entries on number tfd (o's): the app closed it,
 * and what is at tfd now is not the worker's. */
static void ux_epreg_drop(struct ux_obj *o, int tfd)
{
    int k = 0;
    for (int i = 0; i < o->u.w.n_epr; i++)
        if (o->u.w.epr[i].tfd != tfd) o->u.w.epr[k++] = o->u.w.epr[i];
        else shim_fd_close(&o->u.w.epr[i].own);
    o->u.w.n_epr = k;
}

/* Add the entries again on the files now at their numbers, through the
 * library's dup of each set (the set the entry was found in, whatever the
 * app did with its own number since). One already there (EEXIST: the file
 * did not change) stays. */
static int ux_epoll_add(const struct ux_epreg *e, int n)
{
    for (int i = 0; i < n; i++) {
        struct epoll_event ev = e[i].ev;
        if (epoll_ctl(e[i].own, EPOLL_CTL_ADD, e[i].tfd, &ev) && errno != EEXIST) {
            ux_ulog("epoll set %d: could not watch worker event fd %d again: %s", e[i].epfd, e[i].tfd, strerror(errno));
            return -1;
        }
    }
    return 0;
}

/* A thread can copy the table between the alias check and the swap.
 * The app's private copy would still poll the old file. Once the swap
 * has completed, a new copy can only inherit the new file. */
static int ux_worker_watches(struct ux_obj *o)
{
    const char *where;
    int p = ux_private_tables(&where);
    if (p) {
        ux_ulog("worker event fd %d: %s: %s", o->u.w.efd, where,
                p > 0 ? "private file table during replacement" : strerror(errno));
        return -1;
    }
    return ux_epoll_add(o->u.w.epr, o->u.w.n_epr);
}

/* The next close (another preload's, or libc's), resolved once at load
 * (shim_load): close takes no lock, so the shim's own closes (in "void",
 * with the app's threads frozen) and an app thread's are never held by
 * dlsym's. Before it is resolved, the system call. */
static int (*ux_real_close)(int);
static void ux_close_init(void)
{
    void *f = dlsym(RTLD_NEXT, "close");
    __atomic_store_n((void **)&ux_real_close, f, __ATOMIC_SEQ_CST);
}

/* close(2), by its symbol name: a program that includes the shim's source
 * and defines close as a macro (the host tests' hooks) keeps its macro. */
API int ux_close(int fd) __asm__("close");
API int ux_close(int fd)
{
    /* Another thread in a raw child may have won the reset. Even then
     * the forking thread's TLS must never substitute a parent's fd. */
    if (fd >= 0 && fd == ux_keep_fd) {
        shim_image();
        if (fd == ux_keep_fd && !ux_inherited) {
            ux_keep_status = ux_dup2_keep_flags(ux_keep_with, fd);
            return ux_keep_status;
        }
    }
    int (*rc)(int) = (int (*)(int))__atomic_load_n((void **)&ux_real_close, __ATOMIC_SEQ_CST);
    return rc ? rc(fd) : (int)syscall(SYS_close, fd);
}

int nvsnap_ucx_in_use(void)
{
    NOCANCEL;
    shim_image();
    pthread_mutex_lock(&ux_mu);
    int n = 0;
    for (int k = 0; k < ux_n_objs; k++) n += ux_objs[k]->kind == K_CTX;
    pthread_mutex_unlock(&ux_mu);
    return n;
}

int nvsnap_ucx_released(void) { shim_image(); return __atomic_load_n(&ux_released, __ATOMIC_SEQ_CST); }

unsigned nvsnap_ucx_generation(void) { shim_image(); return __atomic_load_n(&ux_generation, __ATOMIC_SEQ_CST); }

static int ux_quiesced;  /* held and drained by nvsnap_ucx_quiesce, nothing destroyed yet */
static int ux_held_for_rebind;  /* rebuilt with UCX work held until peers' maps are in (remap) */

/* ux_mu held: how many contexts are recorded; with any, why they cannot
 * be released ("err ..." in reply, -1), else 0. */
static int ux_refuse_locked(char *reply, size_t n, int *contexts)
{
    char why[256];
    *contexts = 0;
    for (int k = 0; k < ux_n_objs; k++) *contexts += ux_objs[k]->kind == K_CTX;
    const char *bad = *contexts ? ux_unreleasable(why, sizeof(why)) : NULL;
    if (bad) snprintf(reply, n, "err UCX cannot be released: %s", bad);
    return bad ? -1 : 0;
}

/* The checks "quiesce" refuses on: the records (as above) and what the
 * loaded objects import. */
static int ux_refuse(char *reply, size_t n, int *contexts)
{
    pthread_mutex_lock(&ux_mu);
    int r = ux_refuse_locked(reply, n, contexts);
    pthread_mutex_unlock(&ux_mu);
    if (r < 0 || !*contexts) return r;
    struct ux_audit a = { NULL, "", "" };
    ux_audit_holders(&a);
    if (a.sym[0]) {
        snprintf(reply, n, "err UCX cannot be released: %s calls %s, which this library does not handle", a.bad,
                 a.sym);
        return -1;
    }
    return 0;
}

int nvsnap_ucx_quiesce(char *reply, size_t n, int ms)
{
    NOCANCEL;
    shim_image();
    if (ux_inherited) {
        snprintf(reply, n, "err UCX state inherited across fork");
        return -1;
    }
    /* Half made again by a failed rebuild (ux_released may still be 1):
     * a later capture of this process must not pass as nothing to do. */
    if (__atomic_load_n(&ux_poisoned, __ATOMIC_SEQ_CST)) {
        snprintf(reply, n, "%s", UX_POISONED_ERR);
        return -1;
    }
    if (ux_released || ux_quiesced) return 0;
    int contexts;
    if (ux_refuse(reply, n, &contexts) < 0) return -1;
    if (!contexts) return 0;
    /* New work waits from here; the app's threads still run, and free the
     * requests they hold. */
    __atomic_store_n(&ux_closed, 1, __ATOMIC_SEQ_CST);
    if (ux_drain(ux_now() + ms / 1e3) < 0) {
        if (!ux_held_for_rebind) ux_open_gate();  /* a rebuild's hold waits for its remap */
        snprintf(reply, n, "err busy (UCX: %d call(s) in progress, %d request(s) not freed by the app)",
                 __atomic_load_n(&ux_inflight, __ATOMIC_SEQ_CST), __atomic_load_n(&ux_outstanding, __ATOMIC_SEQ_CST));
        return -1;
    }
    /* The drain ran the app's completion callbacks, and calls made before
     * the gate closed have returned: either may have made what cannot be
     * released (memory UCX allocates, a worker on the app's event fd, a
     * library importing a call not handled) after the checks above. Check
     * again, now that nothing more can be made until the gate opens. */
    if (ux_refuse(reply, n, &contexts) < 0) {
        if (!ux_held_for_rebind) ux_open_gate();
        return -1;
    }
    ux_quiesced = 1;
    return 0;
}

/* Launches held again ("hold", or a quiesce refused under it): UCX work
 * a quiesce held runs again, as it did before that quiesce, unless
 * "release" took UCX down or a rebuild holds it until its remap. */
void nvsnap_ucx_unquiesce(void)
{
    NOCANCEL;
    shim_image();
    if (__atomic_load_n(&ux_released, __ATOMIC_SEQ_CST) || !ux_quiesced) return;
    ux_quiesced = 0;
    if (!ux_held_for_rebind) ux_open_gate();
}

/* After a quiesce that is not followed by a release (refused, given up,
 * or a lease that ran out): UCX work runs again, nothing was destroyed. */
void nvsnap_ucx_open(void)
{
    NOCANCEL;
    shim_image();
    if (!__atomic_load_n(&ux_released, __ATOMIC_SEQ_CST) && (ux_quiesced || ux_held_for_rebind)) {
        ux_quiesced = ux_held_for_rebind = 0;
        ux_open_gate();
    }
}

/* Force-close every live endpoint. A close may leave a request that
 * completes only as its worker progresses, and UCX runs the app's callbacks
 * from that progress (a send it cancels). As in the drain, the progress
 * runs without ux_mu and with ux_driving set, so such a callback may call
 * UCX without waiting for the gate this thread holds closed or for ux_mu;
 * with ux_releasing set it cannot make anything new. Each endpoint is
 * marked dead before its close, so a callback closing it again finds a
 * dead one and does not reach UCX twice; it may then free the record, so
 * nothing of the record is read after the close. Only this thread changes
 * the records meanwhile: the gate is closed and nothing is inside UCX. */
static void ux_release_eps(void)
{
    for (;;) {
        pthread_mutex_lock(&ux_mu);
        struct ux_obj *e = NULL;
        for (int k = 0; !e && k < ux_n_objs; k++)
            if (ux_objs[k]->kind == K_EP && ux_objs[k]->real && !ux_objs[k]->dead) e = ux_objs[k];
        if (!e) {
            pthread_mutex_unlock(&ux_mu);
            return;
        }
        void *real = e->real;
        struct ux_ucpl *l = e->lib;
        struct ux_obj *w = e->parent;
        void *wreal = w ? w->real : NULL;
        struct ux_ucpl *wl = w ? w->lib : NULL;
        e->real = NULL;
        e->dead = 1;
        pthread_mutex_unlock(&ux_mu);
        ux_driving = ux_releasing = 1;
        ucp_request_param_t p = { .op_attr_mask = UCP_OP_ATTR_FIELD_FLAGS, .flags = UCP_EP_CLOSE_FLAG_FORCE };
        ucs_status_ptr_t r = l->ep_close_nbx(real, &p);
        if (UCS_PTR_IS_PTR(r)) {
            while (wreal && l->request_check_status(r) == UCS_INPROGRESS) wl->worker_progress(wreal);
            l->request_free(r);
        }
        ux_driving = ux_releasing = 0;
    }
}

/* The app's own dups of a worker's event fd (o's aliases) are numbers the
 * app owns: the shim never dup2s over them (design 4188-4189 R1'), so a
 * worker's event fd with any cannot be moved to a rebuilt worker, and the
 * step that finds them refuses, naming them (code UX_ALIASES_CODE). A
 * false refusal: the capture falls back. */
#define UX_ALIASES_CODE "ucx-efd-aliases"
static void ux_aliases_refusal(char *reply, size_t n, const char *what, int efd, const int *alias, int n_alias)
{
    int k = snprintf(reply, n, "err " UX_ALIASES_CODE ": %s: the app holds dup(s)", what);
    for (int i = 0; i < n_alias && k > 0 && (size_t)k < n; i++)
        k += snprintf(reply + k, n - k, "%s%d", i ? "," : " ", alias[i]);
    if (k > 0 && (size_t)k < n)
        snprintf(reply + k, n - k, " of UCX worker event fd %d, which this library does not write over (the app "
                 "owns those numbers)", efd);
}

/* ux_mu held: a release refused before anything was destroyed drops the
 * library's dups of the app's epoll sets it took. */
static void ux_epr_drop_all(void)
{
    for (int k = 0; k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_WORKER) {
            ux_epreg_free(ux_objs[k]->u.w.epr, ux_objs[k]->u.w.n_epr);
            ux_objs[k]->u.w.epr = NULL;
            ux_objs[k]->u.w.n_epr = 0;
        }
}

int nvsnap_ucx_release(char *reply, size_t n)
{
    NOCANCEL;
    shim_image();
    if (__atomic_load_n(&ux_poisoned, __ATOMIC_SEQ_CST)) {  /* as in nvsnap_ucx_quiesce: broken for good */
        snprintf(reply, n, "%s", UX_POISONED_ERR);
        return -2;
    }
    if (ux_released) return 0;
    if (!ux_quiesced && nvsnap_ucx_quiesce(reply, n, 2000) < 0) return -1;
    pthread_mutex_lock(&ux_mu);
    int contexts = 0, workers = 0, eps = 0, memhs = 0, rkeys = 0;
    /* Nothing is destroyed until all is known to be made again: the
     * records were checked after the drain, and checking them again here
     * costs nothing. An app's epoll entries on a worker's event fd must be
     * read now, while UCX's file is still at its number. A refusal leaves
     * UCX held, as the quiesce left it, and the "resume" that rolls the
     * capture back lets it run. */
    if (ux_refuse_locked(reply, n, &contexts) < 0) {
        pthread_mutex_unlock(&ux_mu);
        return -1;
    }
    for (int k = 0; contexts && k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_WORKER || !o->real || o->u.w.efd < 0) continue;
        ux_epreg_free(o->u.w.epr, o->u.w.n_epr);
        o->u.w.epr = NULL;
        o->u.w.n_epr = 0;
        free(o->u.w.alias);
        o->u.w.alias = NULL;
        o->u.w.n_alias = 0;
        int kcmp = 0;
        /* After a rebuild the app's number holds a file the library put
         * there (its dup2 of the rebuilt worker's event fd over its own
         * stand-in), and the app never closes UCX's event fd: the number
         * is the library's (design 4188-4189 R1'), as is the stand-in it
         * gets at the release below. kcmp checks it is still UCX's file
         * anyway: an app that closed UCX's number (its documented limit)
         * may have another file of its own there. */
        int same = o->u.w.efd == o->u.w.real_efd ? 1 : ux_same_file(o->u.w.efd, o->u.w.real_efd);
        if (same <= 0) {
            snprintf(reply, n, "err UCX cannot be released: the app's number %d for a UCX worker's event fd %s",
                     o->u.w.efd, same < 0 ? "cannot be proven to be the worker's file (kcmp(KCMP_FILE) refused or "
                                            "closed)" : "is another file now");
            ux_epr_drop_all();
            pthread_mutex_unlock(&ux_mu);
            return -1;
        }
        const char *where;
        if (ux_fd_aliases(o->u.w.efd, o->u.w.real_efd, &o->u.w.alias, &o->u.w.n_alias, &where) < 0) {
            if (errno == EXDEV)
                snprintf(reply, n, "err " UX_ALIASES_CODE ": UCX cannot be released (nothing released): a thread "
                         "has a file table of its own (unshare(CLONE_FILES)): its dups and epoll watches of UCX "
                         "worker event fd %d cannot be seen or moved by this library", o->u.w.efd);
            else
                snprintf(reply, n, "err UCX cannot be released: %s: %s: the app's dups of a UCX worker's event fd "
                         "cannot be found, and would stop waking after a rebuild", where, strerror(errno));
            ux_epr_drop_all();
            pthread_mutex_unlock(&ux_mu);
            return -1;
        }
        if (o->u.w.n_alias) {  /* nothing destroyed yet: refused untouched */
            ux_aliases_refusal(reply, n, "UCX cannot be released (nothing released)", o->u.w.efd, o->u.w.alias,
                               o->u.w.n_alias);
            free(o->u.w.alias);
            o->u.w.alias = NULL;
            o->u.w.n_alias = 0;
            ux_epr_drop_all();
            pthread_mutex_unlock(&ux_mu);
            return -1;
        }
        int *nums = ux_efd_numbers(o->u.w.efd, o->u.w.alias, o->u.w.n_alias);
        int r = nums ? ux_epoll_entries_of(nums, 1 + o->u.w.n_alias, &o->u.w.epr, &o->u.w.n_epr, &kcmp)
                     : (errno = ENOMEM, -1);
        free(nums);
        if (r < 0) {
            snprintf(reply, n, "err UCX cannot be released: this process's epoll sets cannot be read (%s%s): the "
                     "app's watch on a UCX worker's event fd would be lost", kcmp ? "kcmp(KCMP_EPOLL_TFD): " : "",
                     strerror(errno));
            ux_epr_drop_all();
            pthread_mutex_unlock(&ux_mu);
            return -1;
        }
    }
    for (int k = 0; k < ux_n_objs; k++) {
        workers += ux_objs[k]->kind == K_WORKER;
        eps += ux_objs[k]->kind == K_EP && !ux_objs[k]->dead;
        memhs += ux_objs[k]->kind == K_MEMH;
        rkeys += ux_objs[k]->kind == K_RKEY && !ux_objs[k]->dead;
    }
    if (!contexts) {
        pthread_mutex_unlock(&ux_mu);
        return 0;
    }
    /* Every stand-in eventfd the rebuild needs, made before anything is
     * destroyed: a worker destroyed without one could not be made again
     * (its event fd number would be lost), so with too few fds free the
     * release refuses and nothing changes. */
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_WORKER || !o->real || o->u.w.efd < 0 || o->u.w.placeholder >= 0) continue;
        if ((o->u.w.placeholder = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK)) >= 0) continue;
        int e = errno;
        for (int j = 0; j < ux_n_objs; j++)
            if (ux_objs[j]->kind == K_WORKER && ux_objs[j]->u.w.placeholder >= 0)
                close(ux_objs[j]->u.w.placeholder), ux_objs[j]->u.w.placeholder = -1;
        snprintf(reply, n, "err UCX cannot be released: no stand-in eventfd for a worker's event fd (%s): nothing "
                 "released", strerror(e));
        ux_epr_drop_all();
        pthread_mutex_unlock(&ux_mu);
        return -1;
    }
    /* Destroy, children first. */
    ux_quiesced = 0;
    __atomic_store_n(&ux_released, 1, __ATOMIC_SEQ_CST);
    ux_wait_requests();
    for (int k = 0; k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_RKEY && ux_objs[k]->real && !ux_objs[k]->dead) {
            ux_objs[k]->lib->rkey_destroy(ux_objs[k]->real);
            ux_objs[k]->real = NULL;
            ux_objs[k]->dead = 1;
        }
    pthread_mutex_unlock(&ux_mu);
    ux_release_eps();
    pthread_mutex_lock(&ux_mu);
    /* The forced closes ran the app's callbacks, which may have made new
     * dups of a worker's event fd (and epoll entries on them) after the
     * list above: list them again, so each moves with the event fd. Now
     * nothing can be refused without leaving half a UCX: a list that
     * cannot be read marks UCX broken (the process must be replaced),
     * never an "ok" with a dup left on a file nothing signals again. */
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_WORKER || !o->real || o->u.w.efd < 0) continue;
        int kcmp = 0, *alias = NULL, n_alias = 0, n_epr = 0;
        struct ux_epreg *epr = NULL;
        /* From UCX's own number (its worker is not destroyed yet), never
         * the app's: a callback may have put a file of its own at the
         * app's number, whose dups are not the worker's. The app's number
         * is left out here and proven again with the dups below. */
        const char *where;
        int r = ux_fd_aliases(o->u.w.real_efd, o->u.w.efd, &alias, &n_alias, &where);
        int *nums = r < 0 ? NULL : ux_efd_numbers(o->u.w.efd, alias, n_alias);
        if (r == 0) r = nums ? ux_epoll_entries_of(nums, 1 + n_alias, &epr, &n_epr, &kcmp) : (errno = ENOMEM, -1);
        free(nums);
        if (r < 0) {
            int e = errno;
            free(alias);
            ux_epreg_free(epr, n_epr);
            ux_epr_drop_all();
            __atomic_store_n(&ux_poisoned, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&ux_mu);
            snprintf(reply, n, "err UCX release: the app's dups of a worker's event fd cannot be listed again after "
                     "its endpoints closed (%s): UCX is half released and never rebuilt: the process must be replaced",
                     strerror(e));
            return -2;
        }
        if (n_alias) {
            /* A dup a callback of the forced closes made: never written
             * over, and UCX is half released already (its endpoints and
             * rkeys are gone): broken for good, never an "ok" with the
             * app's dup on a file nothing signals again. */
            ux_aliases_refusal(reply, n, "UCX release, after its endpoints closed: UCX is half released and never "
                               "rebuilt; the process must be replaced", o->u.w.efd, alias, n_alias);
            free(alias);
            ux_epreg_free(epr, n_epr);
            ux_epr_drop_all();
            __atomic_store_n(&ux_poisoned, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&ux_mu);
            return -2;
        }
        free(o->u.w.alias);
        ux_epreg_free(o->u.w.epr, o->u.w.n_epr);
        o->u.w.alias = NULL, o->u.w.n_alias = 0;
        o->u.w.epr = epr, o->u.w.n_epr = n_epr;
    }
    for (int k = 0; k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_MEMH && ux_objs[k]->real) {
            ux_objs[k]->lib->mem_unmap(ux_objs[k]->parent->real, ux_objs[k]->real);
            ux_objs[k]->real = NULL;
        }
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_WORKER || !o->real) continue;
        /* The app's number gets a stand-in eventfd: at once when it is a
         * dup of UCX's (after a rebuild), else when UCX closes it. A
         * worker_destroy need not check close's result. Require the swap
         * to have completed before restoring any watch on that number. */
        ux_keep_status = -1;
        if (o->u.w.efd >= 0) {
            /* No app dup is left (refused above). After a rebuild the
             * app's number is the shim's dup of UCX's file, proven again
             * just before its dup2 (a callback of the forced closes may
             * have put a file of its own there: then it is left alone and
             * forgotten with its epoll entries). Else UCX's own close of
             * its number puts the stand-in there (close, below). */
            if (o->u.w.real_efd != o->u.w.efd) {
                int a = o->u.w.efd;
                int same = ux_same_file(a, o->u.w.real_efd);
                if (same == 1)
                    ux_keep_status = ux_dup2_keep_flags(o->u.w.placeholder, a);
                else if (!same || errno == EBADF) {
                    ux_epreg_drop(o, a);
                    ux_ulog("worker event fd %d: not the worker's file any more: left alone", a);
                    o->u.w.efd = -1;  /* the app holds no number of it */
                    close(o->u.w.placeholder), o->u.w.placeholder = -1;
                }
            } else
                ux_keep_fd = o->u.w.efd, ux_keep_with = o->u.w.placeholder;
        }
        o->lib->worker_destroy(o->real);
        ux_keep_fd = ux_keep_with = -1;
        o->real = NULL;
        /* The stand-in is at efd now: the app's epoll sets watch it (and
         * CRIU saves them so), until the rebuild moves them on. */
        if (o->u.w.efd >= 0 && (ux_keep_status < 0 || ux_worker_watches(o) < 0)) {
            ux_epr_drop_all();
            __atomic_store_n(&ux_poisoned, 1, __ATOMIC_SEQ_CST);
            pthread_mutex_unlock(&ux_mu);
            snprintf(reply, n, "err UCX release: cannot replace the worker event fd or restore its watches: "
                     "UCX is half released and never rebuilt: the process must be replaced");
            return -2;
        }
        /* The library's dups of the app's sets go at the end of the step:
         * the rebuild finds the entries again on the stand-in. */
        ux_epreg_free(o->u.w.epr, o->u.w.n_epr);
        o->u.w.epr = NULL;
        o->u.w.n_epr = 0;
    }
    for (int k = 0; k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_CTX && ux_objs[k]->real) {
            ux_objs[k]->lib->cleanup(ux_objs[k]->real);
            ux_objs[k]->real = NULL;
        }
    pthread_mutex_unlock(&ux_mu);
    snprintf(reply, n, "ok released %d context(s), %d worker(s), %d endpoint(s), %d memory map(s), %d rkey(s)",
             contexts, workers, eps, memhs, rkeys);
    ux_ulog("%s", reply + 3);
    return 0;
}

/* ux_mu held */
static ucs_status_t ux_rebuild_ctx(struct ux_obj *o)
{
    ucp_config_t *cfg = NULL;
    ucs_status_t s = UCS_OK;
    struct ux_params pp;
    memset(&pp, 0, sizeof(pp));
    pp.p = o->u.c.p;
    pp.p.name = o->u.c.name;
    if (pp.p.field_mask & UX_PARAM_FIELD_NODE_LOCAL_ID)
        memcpy((char *)&pp + UX_NODE_LOCAL_ID_AT, &o->u.c.node_local_id, sizeof(o->u.c.node_local_id));
    if (o->u.c.has_config) {
        s = o->lib->config_read(o->u.c.env_prefix, o->u.c.filename, &cfg);
        for (int i = 0; s == UCS_OK && i < o->u.c.n_mods; i++)
            s = o->lib->config_modify(cfg, o->u.c.mods[i].name, o->u.c.mods[i].value);
    }
    if (s == UCS_OK) s = o->lib->init_version(o->u.c.major, o->u.c.minor, &pp.p, cfg, (ucp_context_h *)&o->real);
    if (cfg) o->lib->config_release(cfg);
    return s;
}

/* ux_mu held */
static ucs_status_t ux_rebuild_worker(struct ux_obj *o)
{
    ucp_worker_params_t p = o->u.w.p;
    p.name = o->u.w.name;
    ucs_status_t s = o->lib->worker_create(o->parent->real, &p, (ucp_worker_h *)&o->real);
    for (int i = 0; s == UCS_OK && i < o->u.w.n_am; i++) s = ux_set_am(o, o->real, &o->u.w.am[i]);
    if (s == UCS_OK && o->u.w.efd >= 0) {
        int fd;
        if ((s = o->lib->worker_get_efd(o->real, &fd)) == UCS_OK) {
            /* The app's dups of the stand-in, as they are now: those the
             * release moved to it, and any the app made while released
             * (one it closed is gone, and its number may be another file
             * of the app's now). Then the app's epoll entries on the
             * stand-in, as they are now: made at the release, by the app
             * while released (by any call), or by CRIU's restore. If either
             * cannot be known (kcmp refused, /proc unreadable), a number is
             * not proven to be the app's dup or watch: nothing is moved,
             * and the rebuild fails rather than dup2 over a file the app
             * owns or report a watch that does not wake. */
            int *al = NULL, nal = 0, kcmp = 0;
            struct ux_epreg *now = NULL;
            int nn = 0, *nums = NULL;
            int same = o->u.w.placeholder < 0 ? (errno = EBADF, -1) : ux_same_file(o->u.w.efd, o->u.w.placeholder);
            const char *where;
            if (same <= 0 || ux_fd_aliases(o->u.w.placeholder, o->u.w.efd, &al, &nal, &where) < 0 ||
                !(nums = ux_efd_numbers(o->u.w.efd, al, nal)) ||
                ux_epoll_entries_of(nums, 1 + nal, &now, &nn, &kcmp) < 0) {
                int e = errno;
                if (!same)
                    ux_ulog("worker event fd %d: the app's number is another file now: left alone", o->u.w.efd);
                else
                    ux_ulog("worker event fd %d: %s%s: the app's number, dups and epoll watches of it cannot be proven",
                            o->u.w.efd, kcmp || same < 0 ? "kcmp: " : "", strerror(e));
                free(al);
                free(nums);
                return UCS_ERR_IO_ERROR;  /* as any failed step here: UCX work keeps waiting */
            }
            free(nums);
            if (nal) {  /* the app's dups of the stand-in, made while released: never written over */
                char why[256];
                ux_aliases_refusal(why, sizeof(why), "UCX cannot be made again", o->u.w.efd, al, nal);
                ux_ulog("%s", why + 4);
                free(al);
                ux_epreg_free(now, nn);
                return UCS_ERR_IO_ERROR;  /* as any failed step here: UCX work keeps waiting */
            }
            free(al);
            free(o->u.w.alias);
            o->u.w.alias = NULL;
            o->u.w.n_alias = 0;
            ux_epreg_free(o->u.w.epr, o->u.w.n_epr);
            o->u.w.epr = now;
            o->u.w.n_epr = nn;
            uint64_t wake = 1;
            if (o->u.w.placeholder >= 0 && write(o->u.w.placeholder, &wake, sizeof(wake)) < 0) {}  /* wake a poll */
            o->u.w.real_efd = fd;
            if (fd != o->u.w.efd && ux_dup2_keep_flags(fd, o->u.w.efd) < 0) s = UCS_ERR_IO_ERROR;
            if (o->u.w.placeholder >= 0) close(o->u.w.placeholder);
            o->u.w.placeholder = -1;
            /* UCX keeps polling fd; the app polls efd and its dups: the same
             * file now. The app's epoll sets watch it again (the signal
             * after the rebuild then wakes them). */
            if (s == UCS_OK && ux_worker_watches(o) < 0) s = UCS_ERR_IO_ERROR;
            ux_epreg_free(o->u.w.epr, o->u.w.n_epr);
            o->u.w.epr = NULL;
            o->u.w.n_epr = 0;
            free(o->u.w.alias);
            o->u.w.alias = NULL;
            o->u.w.n_alias = 0;
        }
    }
    return s;
}


/* ux_mu held: what o's blobs are now, on its rebuilt object. */
static ucs_status_t ux_refresh_blobs(struct ux_obj *o)
{
    ucs_status_t s = UCS_OK;
    for (int i = 0; s == UCS_OK && i < o->n_blobs; i++) {
        struct ux_blob *b = &o->blobs[i];
        free(b->cur);
        b->cur = NULL;
        if (b->type == 'A') {
            ucp_worker_attr_t a = { .field_mask = UCP_WORKER_ATTR_FIELD_ADDRESS };
            if ((s = o->lib->worker_query(o->real, &a)) != UCS_OK) break;
            if ((b->cur = malloc(a.address_length))) memcpy(b->cur, a.address, b->cur_len = a.address_length);
            else s = UCS_ERR_NO_MEMORY;
            o->lib->worker_release_address(o->real, a.address);
        } else {
            void *buf;
            size_t len;
            if ((s = o->lib->rkey_pack(o->parent->real, o->real, &buf, &len)) != UCS_OK) break;
            if ((b->cur = malloc(len))) memcpy(b->cur, buf, b->cur_len = len);
            else s = UCS_ERR_NO_MEMORY;
            o->lib->rkey_buffer_release(buf);
        }
    }
    return s;
}

int nvsnap_ucx_rebuild(char *reply, size_t n, int hold)
{
    NOCANCEL;
    shim_image();
    if (__atomic_load_n(&ux_poisoned, __ATOMIC_SEQ_CST)) {
        snprintf(reply, n, "%s", UX_POISONED_ERR);
        return -1;
    }
    if (!ux_released) {
        if (!hold) nvsnap_ucx_open();  /* "resume" without a release, or without a rebind */
        return 0;
    }
    pthread_mutex_lock(&ux_mu);
    if (ux_poisoned) {  /* a rebuild racing the one that failed */
        pthread_mutex_unlock(&ux_mu);
        snprintf(reply, n, "%s", UX_POISONED_ERR);
        return -1;
    }
    ucs_status_t s = UCS_OK;
    int nc = 0, nw = 0, nm = 0;
    const char *what = "";
    for (int k = 0; s == UCS_OK && k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_CTX && (s = ux_rebuild_ctx(ux_objs[k])) == UCS_OK) nc++;
        else if (s != UCS_OK) what = "context";
    for (int k = 0; s == UCS_OK && k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_WORKER && (s = ux_rebuild_worker(ux_objs[k])) == UCS_OK) nw++;
        else if (s != UCS_OK) what = "worker";
    for (int k = 0; s == UCS_OK && k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_MEMH &&
            (s = ux_objs[k]->lib->mem_map(ux_objs[k]->parent->real, &ux_objs[k]->u.m.p, (ucp_mem_h *)&ux_objs[k]->real)) ==
                UCS_OK)
            nm++;
        else if (s != UCS_OK) what = "memory map";
    for (int k = 0; s == UCS_OK && k < ux_n_objs; k++)
        if ((s = ux_refresh_blobs(ux_objs[k])) != UCS_OK) what = "address or rkey";
    /* Nothing can run on half a UCX, nor can it be made again: new work
     * keeps waiting, for good (ux_poisoned). No undo is tried: what was
     * made cannot be told from what was not. */
    if (s != UCS_OK) __atomic_store_n(&ux_poisoned, 1, __ATOMIC_SEQ_CST);
    pthread_mutex_unlock(&ux_mu);
    if (s != UCS_OK) {
        snprintf(reply, n, "err UCX could not be made again (%s: status %d): it is half made again and never "
                 "rebuilt: the process must be replaced", what, (int)s);
        return -1;
    }
    __atomic_add_fetch(&ux_generation, 1, __ATOMIC_SEQ_CST);
    __atomic_store_n(&ux_released, 0, __ATOMIC_SEQ_CST);
    if (hold) ux_held_for_rebind = 1;
    else ux_open_gate();
    pthread_mutex_lock(&ux_mu);
    for (int k = 0; k < ux_n_objs; k++)
        if (ux_objs[k]->kind == K_WORKER && ux_objs[k]->real) ux_objs[k]->lib->worker_signal(ux_objs[k]->real);
    pthread_mutex_unlock(&ux_mu);
    snprintf(reply, n, "ok rebuilt %d context(s), %d worker(s), %d memory map(s); endpoints and rkeys from before "
             "are dead%s", nc, nw, nm, hold ? "; UCX work held until remap" : "");
    ux_ulog("%s", reply + 3);
    return 0;
}

static void ux_hex(FILE *f, const unsigned char *b, size_t n)
{
    for (size_t i = 0; i < n; i++) fprintf(f, "%02x", b[i]);
}

/* fabmap: this process's old -> new worker addresses and rkeys since its
 * last rebuild, one line each, "ucxa:<old hex> <new hex>" or "ucxr:...",
 * beside the fabric handles and NCCL's verbs rows. Returns how many. */
int nvsnap_ucx_map(FILE *f)
{
    NOCANCEL;
    shim_image();
    int nl = 0;
    pthread_mutex_lock(&ux_mu);
    for (int k = 0; k < ux_n_objs; k++)
        for (int i = 0; i < ux_objs[k]->n_blobs; i++) {
            struct ux_blob *b = &ux_objs[k]->blobs[i];
            if (!b->cur) continue;
            fprintf(f, "ucx%c:", b->type == 'A' ? 'a' : 'r');
            ux_hex(f, b->old, b->old_len);
            fputc(' ', f);
            ux_hex(f, b->cur, b->cur_len);
            fputc('\n', f);
            nl++;
        }
    pthread_mutex_unlock(&ux_mu);
    return nl;
}

static int ux_hexval(char c)
{
    return c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

static void *ux_unhex(const char *s, size_t n, size_t *len)
{
    if (!n || n % 2) return NULL;
    unsigned char *b = malloc(n / 2);
    for (size_t i = 0; b && i < n / 2; i++) {
        int hi = ux_hexval(s[2 * i]), lo = ux_hexval(s[2 * i + 1]);  /* both digits ("%2x" took "0g" as 0) */
        if (hi < 0 || lo < 0) return free(b), NULL;
        b[i] = (unsigned char)(hi << 4 | lo);
    }
    *len = n / 2;
    return b;
}

/* remap with an exchange: the peers' table is this exchange's alone. An
 * earlier restore's rows go (a peer not in this exchange stays dead, as
 * after a first restore); each row's cur stays allocated, as in
 * nvsnap_ucx_rebind_line: a call in flight may hold it. */
/* The exchange being read: its rows reach the table only once the whole
 * exchange has been read and parsed (nvsnap_ucx_rebind_commit). Only the
 * control thread (remap) touches it. */
static struct ux_blob *ux_stage;
static int ux_n_stage;

static void ux_stage_clear(void)
{
    for (int i = 0; i < ux_n_stage; i++) free(ux_stage[i].old), free(ux_stage[i].cur);
    free(ux_stage);
    ux_stage = NULL;
    ux_n_stage = 0;
}

void nvsnap_ucx_rebind_begin(void)
{
    NOCANCEL;
    shim_image();
    ux_stage_clear();
    pthread_mutex_lock(&ux_mu);
    for (int i = 0; i < ux_n_rb; i++) free(ux_rb[i].old);
    __atomic_store_n(&ux_n_rb, 0, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&ux_mu);
}

/* The exchange read whole and parsed: its rows become the table. */
void nvsnap_ucx_rebind_commit(void)
{
    NOCANCEL;
    shim_image();
    /* The staged array (already one row per peer) becomes the table as it
     * is: nothing to allocate here. Readers use ux_rb under ux_mu only.
     * Rows still in the table (none after nvsnap_ucx_rebind_begin) lose
     * their old bytes; each cur stays allocated: a call in flight may
     * hold it. */
    pthread_mutex_lock(&ux_mu);
    for (int i = 0; i < ux_n_rb; i++) free(ux_rb[i].old);
    free(ux_rb);
    ux_rb = ux_stage;
    __atomic_store_n(&ux_n_rb, ux_n_stage, __ATOMIC_RELEASE);
    pthread_mutex_unlock(&ux_mu);
    ux_stage = NULL;
    ux_n_stage = 0;
}

/* remap: one line of the exchange. A UCX line stages a peer's old -> new
 * bytes: 1, or -1 when it does not parse; 0 for any other line. */
int nvsnap_ucx_rebind_line(const char *line)
{
    shim_image();
    if (strncmp(line, "ucxa:", 5) && strncmp(line, "ucxr:", 5)) return 0;
    char type = line[3] == 'a' ? 'A' : 'R';
    const char *o = line + 5, *sp = strchr(o, ' ');
    if (!sp) return -1;
    size_t ol, cl, cn = strcspn(sp + 1, " \r\n");
    void *old = ux_unhex(o, sp - o, &ol), *cur = ux_unhex(sp + 1, cn, &cl);
    if (!old || !cur) return free(old), free(cur), -1;
    int i = 0;  /* staged: no reader sees it before the commit (a later row for the same peer wins) */
    while (i < ux_n_stage && !(ux_stage[i].type == type && ux_stage[i].old_len == ol && !memcmp(ux_stage[i].old, old, ol)))
        i++;
    if (i == ux_n_stage) {
        struct ux_blob *g = realloc(ux_stage, (ux_n_stage + 1) * sizeof(*ux_stage));
        if (!g) return free(old), free(cur), -1;
        ux_stage = g;
        ux_n_stage++;
    } else
        free(ux_stage[i].old), free(ux_stage[i].cur);
    ux_stage[i] = (struct ux_blob){ old, ol, cur, cl, type };
    return 1;
}

/* ---- No list of UCX's RDMA files is kept: a file that appears while UCX
 * opens devices may be another thread's, so when it was opened says nothing
 * about whose it is (external review 2026-12-13 pm). "quiesce" cannot tell
 * UCX's files from others' while UCX holds any, and "release"'s procfs
 * fence, once UCX is destroyed, decides (gpushare.c rdma_fence). */

/* ux_mu held: the peer's entry for the n bytes read at p. An address may
 * be longer than what was kept of it: its first 16 or more bytes (UCX's
 * header names the worker) must match. An rkey (short) must match whole. */
static const struct ux_blob *ux_rebound_prefix(char type, const unsigned char *p, size_t n)
{
    for (int i = 0; i < ux_n_rb; i++) {
        const struct ux_blob *b = &ux_rb[i];
        size_t m = b->old_len < n ? b->old_len : n;
        if (b->type != type || (type == 'A' ? m < 16 : m != b->old_len)) continue;
        if (!memcmp(p, b->old, m)) return b;
    }
    return NULL;
}

/* "remap", once peers' maps are in: make each dead endpoint again to its
 * peer's new address, under the value the app holds, and unpack its rkeys
 * again from the peer's new keys. The app's handles then work as before
 * the release, with no reconnect (an engine that never dials again, as
 * vLLM's NIXL connector, goes on). An endpoint whose peer sent no map (a
 * clone's sources) stays dead. One whose peer sent a map but that UCX
 * cannot make again (or its rkey unpack again) fails the remap: the app
 * would go on with a handle that only returns errors, and the remap would
 * say it worked. Returns how many endpoints, or -1 with reply "err ..."
 * (the others are still made again; a retry tries the dead ones again). */
int nvsnap_ucx_revive(char *reply, size_t n)
{
    NOCANCEL;
    shim_image();
    int ne = 0, nk = 0, bad = 0;
    /* What stays dead, logged once ux_mu is released (a log write may
     * block on a full stderr): counts, with the first peer and status. */
    int e_nomap = 0, e_fail = 0, k_nomap = 0, k_fail = 0, e_st = 0, k_st = 0;
    char h[49] = "";
    size_t h_n = 0;
    pthread_mutex_lock(&ux_mu);
    if (ux_poisoned) {  /* no endpoint on half a UCX */
        pthread_mutex_unlock(&ux_mu);
        snprintf(reply, n, "%s", UX_POISONED_ERR);
        return -1;
    }
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_EP || !o->dead || !o->u.e.revivable || !o->parent || !o->parent->real) continue;
        const struct ux_blob *b = ux_rebound_prefix('A', o->u.e.addr, o->u.e.addr_n);
        if (!b) {  /* stays dead: say which peer, for whoever reads why a connection did not come back */
            if (!e_nomap++) {
                for (size_t i = 0; i < 24 && i < o->u.e.addr_n; i++) sprintf(h + 2 * i, "%02x", o->u.e.addr[i]);
                h_n = o->u.e.addr_n;
            }
            continue;
        }
        ucp_ep_params_t p = o->u.e.p;
        p.address = b->cur;
        p.name = o->u.e.name;
        ucp_ep_h real;
        ucs_status_t st = o->lib->ep_create(o->parent->real, &p, &real);
        if (st != UCS_OK) {
            if (!e_fail++) e_st = (int)st;
            if (!bad++) snprintf(reply, n, "err UCX endpoint to a rebound peer could not be made again (status %d)", (int)st);
            continue;
        }
        o->real = real;
        o->dead = 0;
        ne++;
    }
    for (int k = 0; k < ux_n_objs; k++) {
        struct ux_obj *o = ux_objs[k];
        if (o->kind != K_RKEY || !o->dead || !o->parent || o->parent->dead || !o->parent->real) continue;
        const struct ux_blob *b = ux_rebound_prefix('R', o->u.k.buf, o->u.k.buf_n);
        ucp_rkey_h real;
        if (!b) {
            k_nomap++;
            continue;
        }
        ucs_status_t st = o->lib->ep_rkey_unpack(o->parent->real, b->cur, &real);
        if (st != UCS_OK) {
            if (!k_fail++) k_st = (int)st;
            if (!bad++) snprintf(reply, n, "err UCX rkey on a revived endpoint could not be unpacked again (status %d)", (int)st);
            continue;
        }
        o->real = real;
        o->dead = 0;
        nk++;
    }
    pthread_mutex_unlock(&ux_mu);
    if (e_nomap)
        ux_ulog("%d endpoint(s) have no peer map: stay dead (first to %s..., %zu bytes kept)", e_nomap, h, h_n);
    if (e_fail)
        ux_ulog("%d endpoint(s) to a rebound peer could not be made again (first status %d): stay dead", e_fail, e_st);
    if (k_nomap) ux_ulog("%d rkey(s) on a revived endpoint have no peer map: stay dead", k_nomap);
    if (k_fail)
        ux_ulog("%d rkey(s) on a revived endpoint could not be unpacked again (first status %d): stay dead", k_fail, k_st);
    if (ne || nk) ux_ulog("rebound %d endpoint(s), %d rkey(s) to their peers' new addresses and keys", ne, nk);
    return bad ? -1 : ne;
}

/* Child only, before shim_image publishes the reset. A parent thread may
 * have been reallocating any of these tables. Do not walk or free them,
 * close an fd, or run a destructor. Keep the loaded library bindings. */
static void ux_child_reset(void)
{
    if (ux_n_objs || ux_pending || ux_inflight || ux_inflight_req || ux_outstanding || ux_released || ux_poisoned ||
        ux_configuring || ucx_dev_live || n_ucx_dev_tab)
        ux_inherited = 1;
    ux_objs = NULL;
    ux_n_objs = ux_cap_objs = ux_pending = 0;
    ux_tab = NULL;
    ux_tab_cap = 0;
    ux_rb = ux_stage = NULL;
    ux_n_rb = ux_n_stage = 0;
    ux_n_holders = ux_holders_unknown = ux_n_sites = 0;
    memset(ux_sites, 0, sizeof(ux_sites));
    ux_generation = 0;
    ux_configuring = ux_inflight = ux_inflight_req = ux_outstanding = 0;
    ux_closed = ux_quiesced = ux_held_for_rebind = ux_released = ux_poisoned = 0;
    ux_driving = ux_releasing = ux_keep_status = 0;
    ux_keep_fd = ux_keep_with = -1;
}
