#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Which RDMA files are NCCL's is advisory only (design 4188-4189, R3): it
may make "quiesce" or a pause refuse early. It never decides that a
"release" succeeded, and it never picks what to close. UCX's files are not
attributed at all (external review 2026-12-13 pm: a list made from which
files appeared during UCX's calls took another thread's file for UCX's).

A source guard, no build. The gpushare sources are tokenized (comments,
strings and preprocessor lines told apart), split into top-level functions,
and a call graph is built, in which `ibv.X` stands for the libnvsnap_ibv
function the library binds to it. "Attribution" is:

  * a call of nvsnap_ucx_fds, nvsnap_ibv_fds, ibv.fds, nccl_rdma_fds or
    ucx_rdma_fds;
  * rdma_files or rdma_scan with its last argument (leave NCCL's and UCX's
    files out) anything but a literal 0;
  * a read of ux_own or ux_n_own (UCX's file list, removed: kept here so
    that one coming back is caught).

The test checks that

  * attribution is used only in the functions listed in CONSUMERS (each
    with why it may) and in the functions that make the lists (PROVIDERS);
  * no function do_release can reach (through the call graph) uses it;
  * no value that came from it (a variable it is assigned to or written
    through) is an argument of close, dup2, dup3, close_range or
    R.close_device anywhere;
  * an `if` whose condition uses it answers no "ok" and closes nothing in
    its then-branch;
  * the parse sees what it must (do_release reaches nvsnap_ucx_release and
    nvsnap_ibv_suspend; each consumer uses attribution), so a refactor that
    hides a use from the scan fails it instead of passing it;
  * no list of UCX's files is defined (nvsnap_ucx_fds, ucx_rdma_fds,
    ux_own, ux_rdma_list: when a file was opened says nothing about whose
    it is).

Run: python3 -I tests/gpushare/host/test_attribution_advisory.py
"""

import os
import re
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.normpath(os.path.join(HERE, "../../../docker/agent/gpushare"))
FILES = ("gpushare.c", "nvsnap_ucx.c", "nvsnap_rdma_users.c", "nvsnap_ibv.c")

# Functions that make the lists.
PROVIDERS = {"nccl_rdma_fds", "rdma_files", "rdma_scan", "nvsnap_ibv_fds"}
# UCX's file list by timing, removed (see the docstring).
TIMING = {"nvsnap_ucx_fds", "ucx_rdma_fds", "ux_own_after", "ux_own_prune", "ux_rdma_list"}
# Functions that may use them, and why: each only refuses (or, for a pause,
# reports the counts it refuses on).
CONSUMERS = {
    "do_quiesce": "refuses quiesce on RDMA left outside NCCL's list (none while UCX contexts are held)",
    "do_py": "refuses an mx/nixl pause on RDMA left outside NCCL's list; reports the counts",
    "ibv_tainted": "refuses when NCCL's list cannot be taken (fd_identity_refusal)",
    "nccl_refuse": "refuses when a net plugin holds RDMA outside the lists",
}
ATTR_CALLS = {"nvsnap_ucx_fds", "nvsnap_ibv_fds", "nccl_rdma_fds", "ucx_rdma_fds"}
CLOSERS = {"close", "dup2", "dup3", "close_range", "R.close_device"}

TOKEN = re.compile(r"""
    (?P<comment>/\*.*?\*/|//[^\n]*)
  | (?P<pp>^[ \t]*\#(?:[^\n\\]|\\.)*)
  | (?P<str>"(?:[^"\\\n]|\\.)*")
  | (?P<chr>'(?:[^'\\\n]|\\.)*')
  | (?P<id>[A-Za-z_][A-Za-z_0-9]*)
  | (?P<num>\d[\w.]*)
  | (?P<op>->|\+\+|--|&&|\|\||[<>=!+\-*/%&|^]=|<<|>>|\S)
  | (?P<ws>\s+)
""", re.S | re.M | re.X)


def tokens(text):
    out = []
    for m in TOKEN.finditer(text):
        kind = m.lastgroup
        if kind in ("comment", "pp", "ws"):
            continue
        out.append((kind, m.group(), text.count("\n", 0, m.start()) + 1))
    return out


def match(toks, i):
    """Index of the bracket closing toks[i]."""
    pair = {"(": ")", "{": "}", "[": "]"}[toks[i][1]]
    depth = 0
    for j in range(i, len(toks)):
        if toks[j][1] == toks[i][1]:
            depth += 1
        elif toks[j][1] == pair:
            depth -= 1
            if depth == 0:
                return j
    raise ValueError("unbalanced %s at line %d" % (toks[i][1], toks[i][2]))


def functions(toks):
    """Top-level function definitions: name -> body tokens (inside { })."""
    fns, i = {}, 0
    while i < len(toks):
        if toks[i][1] == "{":
            j = match(toks, i)
            # name ( params ) [attributes] { : walk back over the parameter list.
            k = i - 1
            while k >= 0 and toks[k][1] != ")":
                k -= 1
            if k >= 0 and k > i - 8:
                depth, p = 0, k
                while p >= 0:
                    depth += toks[p][1] == ")"
                    depth -= toks[p][1] == "("
                    if depth == 0:
                        break
                    p -= 1
                if p > 0 and toks[p - 1][0] == "id" and toks[p - 2][1] not in ("=", ","):
                    fns.setdefault(toks[p - 1][1], toks[i + 1:j])
            i = j + 1
        else:
            i += 1
    return fns


def args(body, i):
    """Arguments (token lists) of the call whose "(" is body[i]."""
    j = match(body, i)
    out, cur, depth = [], [], 0
    for t in body[i + 1:j]:
        if t[1] in "([{":
            depth += 1
        elif t[1] in ")]}":
            depth -= 1
        if t[1] == "," and depth == 0:
            out.append(cur)
            cur = []
        else:
            cur.append(t)
    if cur:
        out.append(cur)
    return out


def callee(body, i):
    """The name called at body[i] (an identifier followed by "("), with
    ibv.X and R.X kept whole; None if body[i] is not a call."""
    if body[i][0] != "id" or i + 1 >= len(body) or body[i + 1][1] != "(":
        return None
    if i >= 2 and body[i - 1][1] in (".", "->") and body[i - 2][0] == "id":
        return body[i - 2][1] + "." + body[i][1]
    return body[i][1]


def attribution_at(body, i):
    """Whether body[i] starts a use of attribution."""
    name = callee(body, i)
    if name in ATTR_CALLS or name == "ibv.fds":
        return True
    if name in ("rdma_files", "rdma_scan"):
        a = args(body, i + 1)
        return not (a and len(a[-1]) == 1 and a[-1][0][1] == "0")
    if body[i][1] in ("ux_own", "ux_n_own") and (i == 0 or body[i - 1][1] not in (".", "->")):
        nxt = body[i + 1][1] if i + 1 < len(body) else ""
        return nxt != "="  # a write (ux_n_own = 0) is not a use
    return False


class Source:
    def __init__(self):
        self.fns, self.ibv = {}, {}
        for f in FILES:
            with open(os.path.join(SRC, f)) as fh:
                text = fh.read()
            for name, body in functions(tokens(text)).items():
                self.fns.setdefault(name, body)
            # *(void **)&ibv.X = real_dlsym()(h, "nvsnap_ibv_X");
            for m in re.finditer(r'&ibv\.(\w+)\s*=\s*real_dlsym\(\)\(\w+,\s*"(\w+)"\)', text):
                self.ibv["ibv." + m.group(1)] = m.group(2)

    def calls(self, name):
        body = self.fns.get(name, [])
        out = set()
        for i in range(len(body)):
            c = callee(body, i)
            if c:
                out.add(self.ibv.get(c, c))
        return out

    def reachable(self, root):
        seen, todo = set(), [root]
        while todo:
            f = todo.pop()
            if f in seen or f not in self.fns:
                continue
            seen.add(f)
            todo.extend(self.calls(f))
        return seen

    def uses(self, name):
        body = self.fns[name]
        return [body[i][2] for i in range(len(body)) if attribution_at(body, i)]

    def tainted(self, name):
        """Variables that take attribution: assigned from an expression
        using it, or written through &v in such a call."""
        body, out = self.fns[name], set()
        for i in range(len(body)):
            if not attribution_at(body, i):
                continue
            # The statement it is in.
            s = i
            while s > 0 and body[s - 1][1] not in (";", "{", "}"):
                s -= 1
            for k in range(s, i):
                if body[k][1] == "=" and body[k - 1][0] == "id":
                    out.add(body[k - 1][1])
            if body[i + 1][1] == "(":
                for a in args(body, i + 1):
                    if len(a) == 2 and a[0][1] == "&" and a[1][0] == "id":
                        out.add(a[1][1])
        return out


class AttributionAdvisory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = Source()

    def test_the_parse_sees_the_release_path(self):
        r = self.src.reachable("do_release")
        for f in ("do_release", "nvsnap_ucx_release", "nvsnap_ibv_suspend", "valloc_drop"):
            self.assertIn(f, r, "the call graph lost %s: the guard would see nothing" % f)
        for f in list(CONSUMERS) + sorted(PROVIDERS):
            self.assertIn(f, self.src.fns, "%s is gone: update the lists here with why" % f)
        for f in CONSUMERS:
            self.assertTrue(self.src.uses(f), "%s no longer uses attribution: drop it from CONSUMERS" % f)

    def test_no_list_of_ucx_files_by_timing(self):
        back = sorted(TIMING & set(self.src.fns))
        self.assertEqual(back, [], "a list of UCX's files made from when they were opened is back")
        for f, body in self.src.fns.items():
            for i in range(len(body)):
                self.assertNotIn(body[i][1], ("ux_own", "ux_n_own"), "%s:%d" % (f, body[i][2]))

    def test_attribution_is_used_only_where_it_may_refuse(self):
        bad = {f: self.src.uses(f) for f in self.src.fns
               if f not in CONSUMERS and f not in PROVIDERS and self.src.uses(f)}
        self.assertEqual(bad, {}, "attribution (NCCL's/UCX's file lists) used outside the advisory checks "
                                  "(function: lines); R3: it may only refuse early")

    def test_nothing_the_release_runs_uses_attribution(self):
        r = self.src.reachable("do_release")
        bad = {f: self.src.uses(f) for f in sorted(r) if self.src.uses(f)}
        self.assertEqual(bad, {}, "release reaches attribution (function: lines): its success may not "
                                  "depend on which files are NCCL's or UCX's")

    def test_no_attribution_value_is_closed(self):
        bad = []
        for f, body in self.src.fns.items():
            taint = self.src.tainted(f)
            for i in range(len(body)):
                c = callee(body, i)
                if c not in CLOSERS:
                    continue
                for a in args(body, i + 1):
                    hit = any(attribution_at(a, k) for k in range(len(a))) or \
                        any(t[0] == "id" and t[1] in taint for t in a)
                    if hit:
                        bad.append("%s:%d %s" % (f, body[i][2], c))
        self.assertEqual(bad, [], "a file picked by attribution is closed or written over")

    def test_a_branch_on_attribution_never_answers_ok_or_closes(self):
        bad = []
        for f, body in self.src.fns.items():
            taint = self.src.tainted(f)
            for i in range(len(body)):
                if body[i][1] != "if" or body[i + 1][1] != "(":
                    continue
                j = match(body, i + 1)
                cond = body[i + 2:j]
                if not (any(attribution_at(cond, k) for k in range(len(cond))) or
                        any(t[0] == "id" and t[1] in taint for t in cond)):
                    continue
                k = j + 1
                if body[k][1] == "{":
                    then = body[k + 1:match(body, k)]
                else:
                    e = k
                    while body[e][1] != ";":
                        e = match(body, e) if body[e][1] in "([{" else e
                        e += 1
                    then = body[k:e]
                for t in range(len(then)):
                    if then[t][0] == "str" and then[t][1].startswith('"ok'):
                        bad.append("%s:%d answers %s" % (f, then[t][2], then[t][1]))
                    if callee(then, t) in CLOSERS:
                        bad.append("%s:%d %s" % (f, then[t][2], callee(then, t)))
        self.assertEqual(bad, [], "a branch taken on attribution answers ok or closes")


if __name__ == "__main__":
    unittest.main()
