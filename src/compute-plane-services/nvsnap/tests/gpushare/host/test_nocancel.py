#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""No app thread is cancelled inside the shim (review of #4189, pass 22).

An app thread can be cancelled (pthread_cancel) at any cancellation point:
a condition wait, a sleep, a write. Inside the shim it would leave with a
lock held, a gate entered, or a record half made (a vop range, a pend), and
every later call would wait for good. Three review passes found such holes
one at a time (kmu, the gate's wait, vop_begin). The rule is structural:
every function an app thread can enter the shim through starts with
NOCANCEL, which disables cancellation for the call and restores the
caller's state on every return. A cancel requested meanwhile acts at the
app's next cancellation point.

This test checks the rule from the source, so a new entry point cannot
miss it:

  * the source is preprocessed (macros such as GATED and EXPORT expanded),
    and every function is parsed with the calls it makes;
  * a function "locks" if it takes a mutex, waits on a condition variable,
    sleeps, or enters a gate, or calls one that does;
  * every .c and .h file in the library's directory that it includes is
    scanned with it, and every .c file there is a library scanned here, one
    included by one, or the tool (NOT_LIBRARY);
  * a function "locks" if it takes a mutex, a semaphore, a barrier or a
    spin lock, waits on a condition variable, sleeps, or enters a gate, or
    calls one that does;
  * an entry point is a function the library exports (any definition that
    is not static and has default visibility, also one the library calls
    itself, as dlsym), one nothing in the library calls, or one whose
    address is taken (the hook table, cuGetProcAddress's wrappers,
    callbacks);
  * every entry point that locks has NOCANCEL as its first statement (not
    in a nested block), or only forwards to one that does (return
    g(args);), except the threads the library starts itself and its fork
    and signal handlers, and the entry points that cannot start with it
    (SHELLS), listed below with the reason; a SHELL takes no lock itself
    and calls only lockers that start with NOCANCEL.

It also checks that the scan can fail: the same scan of a copy with NOCANCEL
taken out of one wrapper must name that wrapper. The behaviour (a cancelled
thread leaves nothing held; the caller's cancel state and a deferred cancel
survive the call) is tested in test_fd_identity.py.

Run: python3 -I tests/gpushare/host/test_nocancel.py
(CUDA_INC: the directory with cuda.h; IBV_INC: the one with
infiniband/verbs.h.)
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
CUDA_INC = os.environ.get("CUDA_INC", "/usr/local/cuda/include")
IBV_INC = os.environ.get("IBV_INC", "/usr/include")

# The library's own threads and handlers: no app code holds a handle to
# them (pthread_create's thread id stays in the library), so none is
# cancelled by the app; fork and signal handlers run where no cancel acts.
OWN = {
    "gpushare.c": {
        "ctl_main": "the control thread (its own)",
        "keeper_main": "the keeper thread (its own)",
        "ksend_main": "a handoff's sender thread (its own, detached)",
        "kwhose_main": "an import lookup thread of the keeper's (its own, detached)",
        "sync_main": "the sync thread (its own)",
        "prefault_main": "a prefault thread (its own, joined)",
        "shim_atfork_child": "atfork child handler: one thread, no cancel",
        "shim_load": "the library constructor: runs at load, before any app thread",
        "on_fault": "fault signal handler",
    },
    "nvsnap_ibv.c": {},
}

# Entry points that cannot start with NOCANCEL: each takes no lock itself,
# and every path they take to a lock enters a guarded function first.
SHELLS = {
    "gpushare.c": {
        "poll": "a cancellation point; ev_control_table guards the temporary files before the wait",
        "ppoll": "the same cancellation and cleanup contract as poll",
        "dlsym": "its last lookup is a tail call (glibc resolves RTLD_NEXT from the object that calls it), which "
                 "NOCANCEL's cleanup on return would prevent; what it wraps is in dlsym_cu and dlsym_nccl, "
                 "which start with NOCANCEL",
    },
    "nvsnap_ibv.c": {
        "ibv_get_async_event": "waits in poll as the real call waits in read; its gate work is in "
                               "async_arm and async_take",
    },
}

LOCKS = re.compile(r"\b(pthread_mutex_lock|pthread_mutex_trylock|pthread_mutex_timedlock|pthread_mutex_clocklock|"
                   r"pthread_cond_wait|pthread_cond_timedwait|pthread_cond_clockwait|pthread_rwlock_\w*lock|"
                   r"sem_wait|sem_trywait|sem_timedwait|sem_clockwait|pthread_barrier_wait|pthread_spin_lock|"
                   r"pthread_spin_trylock|lock_within|kmu_lock|gate_enter|usleep|nanosleep|clock_nanosleep|sleep|"
                   r"pthread_join|pthread_timedjoin_np|pthread_clockjoin_np)\s*\(")
# What NOCANCEL expands to, as the first statement of a body.
GUARD = re.compile(r"\s*int\s+nocancel_cs_\s+__attribute__\s*\(\(\s*cleanup\s*\(\s*nocancel_restore\s*\)")
# Libraries built with -fvisibility=hidden (Makefile): only a definition
# marked visibility("default") is exported there.
HIDDEN = {"gpushare.c": False, "nvsnap_ibv.c": True}
# The .c files in the directory that are no library's.
NOT_LIBRARY = {"nvsnap-gpu-suspend.c": "the tool (a program, no app thread runs it)"}


def preprocess(path, extra):
    p = subprocess.run(["gcc", "-E", "-I", SRC, "-I", CUDA_INC, "-I", IBV_INC] + extra + [path],
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-2000:])
    # Keep only the text from the files in the library's directory (line
    # markers: as gcc opened them, relative to its working directory).
    keep, out, home = False, [], os.path.realpath(os.path.dirname(os.path.abspath(path)))
    for ln in p.stdout.splitlines():
        m = re.match(r'# \d+ "([^"]+)"', ln)
        if m:
            f = m.group(1)
            keep = not f.startswith("<") and os.path.realpath(os.path.dirname(os.path.abspath(f))) == home
            continue
        if keep:
            out.append(ln)
    text = "\n".join(out)
    # visibility("x") survives the string blanking below as visibility_x.
    text = re.sub(r'visibility\s*\(\s*"(\w+)"\s*\)', r"visibility_\1", text)
    text = re.sub(r'"(\\.|[^"\\])*"', '""', text)
    text = re.sub(r"'(\\.|[^'\\])*'", "''", text)
    return text


def functions(text):
    """name -> body text, for every function defined at file scope."""
    return definitions(text)[0]


def definitions(text):
    """(name -> body text, name -> declaration before the body), for every
    function defined at file scope."""
    funcs, heads, depth, start, last = {}, {}, 0, 0, 0
    i, n = 0, len(text)
    while i < n:
        c = text[i]
        if c == "{":
            if depth == 0:
                head = text[last:i]
                # name(params), or (name)(params): a parenthesized declarator
                m = re.search(r"\(?\s*(\w+)\s*\)?\s*\(((?:[^()]|\([^()]*(?:\([^()]*\)[^()]*)*\))*)\)\s*"
                              r"(?:__attribute__\s*\(\(.*\)\)\s*)?$", head, re.S)
                is_fn = m and "=" not in head[head.rfind(";") + 1:] and m.group(1) not in (
                    "if", "for", "while", "switch", "sizeof", "__attribute__", "__typeof__", "typeof")
                start = i
                fname = m.group(1) if is_fn else None
                fhead = head
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                if fname:
                    funcs[fname] = text[start + 1:i]
                    heads[fname] = fhead
                last = i + 1
        elif c == ";" and depth == 0:
            last = i + 1
        i += 1
    return funcs, heads


def analyse(text, hidden=False):
    """Returns (functions, the calls of each, the ones that lock, entry
    points, guarded ones). hidden: built with -fvisibility=hidden."""
    funcs, heads = definitions(text)
    names = set(funcs)
    calls = {f: {m.group(1) for m in re.finditer(r"\b(\w+)\s*\(", body) if m.group(1) in names}
             for f, body in funcs.items()}
    called = set().union(*[calls[f] - {f} for f in names])
    # Address taken: named, not called, inside a body or outside every body
    # (the hook table, initializers).
    addr = set()
    outside = text
    for f, body in funcs.items():
        outside = outside.replace(body, " ")
        addr |= {m.group(1) for m in re.finditer(r"\b(\w+)\b(?!\s*\()", body) if m.group(1) in names - {f}}
    addr |= {m.group(1) for m in re.finditer(r"\b(\w+)\b(?!\s*\()", outside) if m.group(1) in names}
    exported = set(re.findall(r"\b(\w+)\s*\([^;{}]*\)\s*__asm__", text))
    locks = {f for f, body in funcs.items() if LOCKS.search(body)}
    changed = True
    while changed:
        changed = False
        for f in names - locks:
            if calls[f] & locks:
                locks.add(f)
                changed = True
    # Exported: not static, and default visibility.
    exported |= {f for f, h in heads.items() if not re.search(r"\bstatic\b", h) and
                 ("visibility_default" in h if hidden else "visibility_hidden" not in h)}
    roots = {f for f in names if f in addr or f in exported or f not in called}
    guarded = {f for f, body in funcs.items() if GUARD.match(body)}
    # A forwarder, whose whole body is "return g(args);" with g guarded and
    # args that lock nothing, is guarded by g.
    for f, body in funcs.items():
        m = re.fullmatch(r"\s*return\s+(\w+)\s*\((.*)\)\s*;\s*", body, re.S)
        if m and m.group(1) in guarded and not (calls[f] - {m.group(1)}) & locks:
            guarded.add(f)
    return funcs, calls, locks, roots, guarded


def unguarded(path, extra, own, shells):
    """Entry points without NOCANCEL, including shells with a path to an unguarded lock."""
    text = preprocess(path, extra)
    funcs, calls, locks, roots, guarded = analyse(text, HIDDEN.get(os.path.basename(path), False))
    # A shell may reach the guarded operation through a helper, as poll
    # does through stand_in and ev_use. Walk all paths until a guard.
    def reaches_lock(start):
        todo, seen = [start], set()
        while todo:
            name = todo.pop()
            if name in seen or name in guarded:
                continue
            seen.add(name)
            if LOCKS.search(funcs[name]):
                return True
            todo.extend(calls[name] & locks)
        return False

    bad = set()
    for f in roots & locks:
        if f in guarded or f in own:
            continue
        if f in shells and not reaches_lock(f):
            continue
        bad.add(f)
    missing = [f for f in list(own) + list(shells) if f not in funcs]
    return sorted(bad), funcs, missing


# Copies of the source with NOCANCEL taken out of one function, and the
# entry point the scan must then name.
CUTS = (
    ("gpushare.c", r"(static CUresult w_map\([^)]*\)\s*\{\s*)NOCANCEL;\s*", "w_map"),
    ("gpushare.c", r"(\{ )NOCANCEL; (gate_enter\(&g\); CUresult r_ = REAL\(r_##name, #name\))", "w_cuLaunchKernel"),
    ("gpushare.c", r"(\{ )NOCANCEL; (gate_enter\(&mgate\); CUresult r_ = REAL\(r_##name, #name\))", "w_cuMemcpy"),
    # a forwarder is guarded only by what it forwards to
    ("gpushare.c", r"(static CUresult w_export\([^)]*\)\s*\{\s*)NOCANCEL;\s*", "cuMemExportToShareableHandle_export"),
    ("nvsnap_ibv.c", r"(static int w_poll_cq\([^)]*\)\s*\{\s*)NOCANCEL;\s*", "w_poll_cq"),
    # a parenthesized declarator: int (ibv_query_port)(...)
    ("nvsnap_ibv.c", r"(EXPORT int \(ibv_query_port\)\([^)]*\)\s*\{\s*)NOCANCEL;\s*", "ibv_query_port"),
    # a SHELL is fine only while every locker it calls is guarded
    ("nvsnap_ibv.c", r"(static int async_take\([^)]*\)\s*\{\s*)NOCANCEL;\s*", "ibv_get_async_event"),
    ("gpushare.c", r"(static void \*dlsym_nccl\([^)]*\)\s*\{\s*)NOCANCEL;\s*", "dlsym"),
)


def scan_edit(lib, edit, extra_files=None, shells=None):
    """The scan of a copy of the directory with lib edited (and files
    added): the entry points it names."""
    tmp = tempfile.mkdtemp()
    try:
        for fn in os.listdir(SRC):
            if fn.endswith((".c", ".h")):
                shutil.copy(os.path.join(SRC, fn), tmp)
        with open(os.path.join(tmp, lib)) as f:
            src = f.read()
        src2 = edit(src)
        assert src2 != src, "edit did not apply"
        with open(os.path.join(tmp, lib), "w") as f:
            f.write(src2)
        for name, text in (extra_files or {}).items():
            with open(os.path.join(tmp, name), "w") as f:
                f.write(text)
        bad, _, _ = unguarded(os.path.join(tmp, lib), ["-I", tmp], OWN[lib], SHELLS[lib] if shells is None else shells)
        return bad
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


class NoCancel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which("gcc") or not os.path.exists(os.path.join(CUDA_INC, "cuda.h")):
            raise unittest.SkipTest("needs gcc and cuda.h (CUDA_INC)")
        if not os.path.exists(os.path.join(IBV_INC, "infiniband", "verbs.h")):
            raise unittest.SkipTest("needs infiniband/verbs.h (IBV_INC)")

    def test_every_entry_point_that_locks_starts_with_nocancel(self):
        for lib in ("gpushare.c", "nvsnap_ibv.c"):
            with self.subTest(lib=lib):
                bad, funcs, missing = unguarded(os.path.join(SRC, lib), [], OWN[lib], SHELLS[lib])
                self.assertGreater(len(funcs), 100, "the parser found too few functions in %s" % lib)
                self.assertEqual(missing, [], "%s: listed exceptions that are not functions there" % lib)
                self.assertEqual(bad, [], "%s: entry points that lock without NOCANCEL" % lib)

    def test_the_scan_names_an_entry_point_without_nocancel(self):
        tmp = tempfile.mkdtemp()
        try:
            for lib, pat, name in CUTS:
                with self.subTest(name=name):
                    with open(os.path.join(SRC, lib)) as f:
                        cut, k = re.subn(pat, r"\1\2" if r"(gate_enter" in pat else r"\1", f.read(), count=1)
                    self.assertEqual(k, 1, "pattern for %s not found" % name)
                    for fn in os.listdir(SRC):
                        if fn.endswith((".c", ".h")):
                            shutil.copy(os.path.join(SRC, fn), tmp)
                    with open(os.path.join(tmp, lib), "w") as f:
                        f.write(cut)
                    bad, _, _ = unguarded(os.path.join(tmp, lib), ["-I", tmp], OWN[lib], SHELLS[lib])
                    self.assertIn(name, bad)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_every_c_file_is_scanned_or_listed(self):
        with open(os.path.join(SRC, "Makefile")) as f:
            mk = f.read()
        libs = set(OWN)
        included = set()
        for lib in libs:
            with open(os.path.join(SRC, lib)) as f:
                included |= set(re.findall(r'#include "([^"]+\.c)"', f.read()))
        for fn in sorted(os.listdir(SRC)):
            if fn.endswith(".c"):
                self.assertTrue(fn in libs or fn in included or fn in NOT_LIBRARY, "%s is not scanned" % fn)
        # HIDDEN as the Makefile builds each library
        for lib in libs:
            rule = [ln for ln in mk.replace("\\\n", " ").splitlines() if " " + lib in ln and "-shared" in ln]
            self.assertEqual(len(rule), 1, "no single Makefile rule builds %s" % lib)
            self.assertEqual("-fvisibility=hidden" in rule[0], HIDDEN[lib], lib)

    # Review of #4189 (pass 23): ways a locking entry point without
    # NOCANCEL passed the scan.
    def test_an_exported_function_the_library_also_calls_is_an_entry_point(self):
        text = preprocess(os.path.join(SRC, "gpushare.c"), [])
        funcs, calls, locks, roots, guarded = analyse(text)
        # dlsym is exported (over glibc's), called by the library too (do_py),
        # and reaches locks (wrapper_for, nccl_sym): scanned, and passes only
        # as a listed SHELL.
        self.assertIn("dlsym", roots)
        self.assertIn("dlsym", locks)
        self.assertNotIn("dlsym", guarded)
        bad, _, _ = unguarded(os.path.join(SRC, "gpushare.c"), [], OWN["gpushare.c"], {})
        self.assertIn("dlsym", bad)

        def edit(s):
            s = re.sub(r"(void nvsnap_gpushare_rdma_fd\(int fd, int open\)\s*\{\s*)NOCANCEL;\s*", r"\1", s, count=1)
            return s.replace("static int rref_ok(int fd)\n{\n",
                             "static int rref_ok(int fd)\n{\n    if (fd < -1) nvsnap_gpushare_rdma_fd(fd, 0);\n", 1)
        self.assertIn("nvsnap_gpushare_rdma_fd", scan_edit("gpushare.c", edit))

    def test_both_waits_require_a_guard_before_the_file_table_check(self):
        def edit(s):
            return re.sub(r"(static int ev_control_table\(void\)\s*\{[^{}]*?)NOCANCEL;", r"\1", s, count=1)
        bad = scan_edit("gpushare.c", edit)
        for name in ("poll", "ppoll"):
            self.assertIn(name, bad)

    def test_a_guard_in_a_nested_block_is_not_a_guard(self):
        def edit(s):
            return re.sub(r"(static int w_poll_cq\([^)]*\)\s*\{\s*)NOCANCEL;", r"\1{ NOCANCEL; }", s, count=1)
        self.assertIn("w_poll_cq", scan_edit("nvsnap_ibv.c", edit))

    def test_a_guard_after_another_statement_is_not_a_guard(self):
        def edit(s):
            return re.sub(r"(static int w_poll_cq\([^)]*\)\s*\{\s*)NOCANCEL;", r"\1(void)0; NOCANCEL;", s, count=1)
        self.assertIn("w_poll_cq", scan_edit("nvsnap_ibv.c", edit))

    def test_a_wrapper_in_a_new_included_file_is_scanned(self):
        extra = {"newwrap.c": "int nvsnap_new_entry(void) { pthread_mutex_lock(&mu); pthread_mutex_unlock(&mu); "
                              "return 0; }\n"}

        def edit(s):
            return s.replace('#include "nvsnap_rdma_users.c"', '#include "nvsnap_rdma_users.c"\n#include "newwrap.c"', 1)
        self.assertIn("nvsnap_new_entry", scan_edit("gpushare.c", edit, extra))

    def test_semaphores_barriers_and_spin_locks_lock(self):
        for call in ("sem_wait(&s_)", "pthread_barrier_wait(&b_)", "pthread_spin_lock(&p_)"):
            with self.subTest(call=call):
                extra = {"newwrap.c": "#include <semaphore.h>\nstatic sem_t s_; static pthread_barrier_t b_; "
                                      "static pthread_spinlock_t p_;\n"
                                      "int nvsnap_new_entry(void) { %s; return 0; }\n" % call}

                def edit(s):
                    return s.replace('#include "nvsnap_rdma_users.c"',
                                     '#include "nvsnap_rdma_users.c"\n#include "newwrap.c"', 1)
                self.assertIn("nvsnap_new_entry", scan_edit("gpushare.c", edit, extra))


if __name__ == "__main__":
    unittest.main(verbosity=2)
