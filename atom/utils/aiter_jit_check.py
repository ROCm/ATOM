# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A startup check of AITER's JIT cache (``ATOM_CHECK_AITER_JIT``, on by default).

AITER imports any ``module_*.so`` its JIT directory already holds without looking
at the sources, so a cache built before an AITER C++ / HIP change keeps running
the old code, with no error: an OPUS logits module built before it learned an
output argument silently never wrote that output. A module is reported when it is
older than its sources (the files its build lists, and the headers beside them):
than the last commit that touched them in the AITER git checkout, or, for a source
with uncommitted changes, than that file's mtime. A commit dates a source, not its
arrival: a module built before a pull brought in a commit made earlier than the build
is not reported (file mtimes would catch it, but would flag every module of a JIT dir
older than a fresh clone). Read-only: nothing is rebuilt,
moved or changed. An AITER without a git checkout (installed in an image) is not
checked. Listing the modules' sources and the three git calls for all of them share a
time budget; what it leaves unchecked is counted in the summary log line.
"""

import datetime
import glob
import logging
import os
import subprocess
import time

logger = logging.getLogger("atom")

_HEADERS = (".h", ".hpp", ".cuh", ".inc")
BUDGET_S = 10.0  # the listing and the three git calls


def _git(root, args, deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("AITER JIT check: time budget spent")
    out = subprocess.run(
        ["git", "-C", root, *args],
        capture_output=True,
        text=True,
        timeout=left,
        check=False,
        # read-only: `git status` would otherwise refresh and rewrite the index
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    )
    return out.stdout if out.returncode == 0 else None


def stale_modules(jit_dir, root, srcs_of, budget=BUDGET_S):
    """`(stale, checked, total)`: `stale` the (name, the .so's mtime, its sources'
    newest time) of every ``module_*.so`` in `jit_dir` older than its sources in the
    git checkout `root` -- a source's time is its last commit's, or its mtime where it
    has uncommitted changes; `checked` how many of the `total` modules were compared.
    `srcs_of(name)`: the module's source paths, None if unknown. The listing and the
    git calls stop at `budget` seconds; comparing their output does not."""
    deadline = time.monotonic() + budget
    sos = sorted(glob.glob(os.path.join(jit_dir, "module_*.so")))
    modules = {}  # name -> (.so path, its sources and the headers beside them)
    for so in sos:
        if time.monotonic() > deadline:
            return [], 0, len(sos)
        name = os.path.basename(so)[: -len(".so")]
        paths = set()
        for src in srcs_of(name) or ():
            src = os.path.realpath(src)
            if os.path.isdir(src):
                paths.add(src)
            elif os.path.isfile(src):
                paths.add(src)
                d = os.path.dirname(src)
                paths.update(
                    os.path.join(d, f) for f in os.listdir(d) if f.endswith(_HEADERS)
                )
        if paths:
            modules[name] = (so, paths)
    if not modules:
        return [], 0, len(sos)
    try:
        top = _git(root, ["rev-parse", "--show-toplevel"], deadline)
        if top is None:  # no git checkout: nothing to compare with
            return [], 0, len(sos)
        log = None
        top = os.path.realpath(top.strip())
        # a path outside the checkout would fail the one `git log` for all of them,
        # and has no commit to date it: a module with no other source is not checked
        modules = {
            n: (so, {p for p in ps if p.startswith(top + os.sep)})
            for n, (so, ps) in modules.items()
        }
        modules = {n: m for n, m in modules.items() if m[1]}
        if not modules:
            return [], 0, len(sos)
        every = sorted(set().union(*(p for _, p in modules.values())))
        # newest commit time of each path (a file, or a directory: any file under it)
        log = _git(
            root, ["log", "--format=%x00%ct", "--name-only", "--", *every], deadline
        )
        status = _git(root, ["status", "--porcelain", "--", *every], deadline) or ""
    except (TimeoutError, subprocess.TimeoutExpired):
        return [], 0, len(sos)
    if log is None:
        return [], 0, len(sos)
    committed = {}
    for entry in log.split("\0")[1:]:
        when, *files = entry.split("\n")
        for f in files:
            if f and f not in committed:
                committed[f] = int(when)
    changed = {line[3:].strip() for line in status.splitlines() if len(line) > 3}

    def newest(path):
        rel = os.path.relpath(path, top)
        times = [t for f, t in committed.items() if f == rel or f.startswith(rel + "/")]
        dirty = [f for f in changed if f == rel or f.startswith(rel + "/")]
        times += [
            os.path.getmtime(os.path.join(top, f))
            for f in dirty
            if os.path.exists(os.path.join(top, f))
        ]
        return max(times, default=0)

    stale = []
    for name, (so, paths) in modules.items():
        built, latest = os.path.getmtime(so), max(newest(p) for p in paths)
        if latest > built:
            stale.append((name, built, latest))
    return stale, len(modules), len(sos)


def check_aiter_jit(config, rank):
    """Warns, from the first device's process of each server on a machine, about
    every stale AITER JIT module; returns their names. A config without the pipeline
    or local rank fields (a test's stand-in) skips it with a debug line."""
    try:
        from atom.config import local_device_index

        if local_device_index(config, rank) != 0:
            return []
        import json

        from aiter.jit import core

        jit_dir = core.get_user_jit_dir()
        here = os.path.dirname(os.path.abspath(core.__file__))
        root = os.path.dirname(here)
        with open(os.path.join(here, "optCompilerConfig.json")) as f:
            known = set(json.load(f))

        def srcs_of(name):
            # a .so AITER's build config does not name (another tool's, a stale
            # name) is skipped: asking AITER about it makes it complain
            if name not in known:
                return None
            try:
                return core.get_args_of_build(name)["srcs"]
            except Exception:  # a config entry it cannot resolve
                logger.debug("AITER JIT check: no sources for %s", name, exc_info=True)
                return None

        t0 = time.monotonic()
        stale, checked, total = stale_modules(jit_dir, root, srcs_of)
    except Exception:  # a check must never stop a server
        logger.debug("AITER JIT check skipped", exc_info=True)
        return []
    logger.info(
        "AITER JIT check of %s: %d of %d modules checked (%d not: unknown sources, no "
        "git checkout or the %.0f s budget), %d older than their sources, %.1f s",
        jit_dir,
        checked,
        total,
        total - checked,
        BUDGET_S,
        len(stale),
        time.monotonic() - t0,
    )

    def utc(t):
        return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%MZ"
        )

    for name, built, changed in stale:
        logger.warning(
            "AITER JIT module %s was built %s, before its sources last changed (%s): "
            "it may run old code. Delete %s.so to rebuild it, or use a fresh "
            "AITER_JIT_DIR.",
            name,
            utc(built),
            utc(changed),
            os.path.join(jit_dir, name),
        )
    return [s[0] for s in stale]
