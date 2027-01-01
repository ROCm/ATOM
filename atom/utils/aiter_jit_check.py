# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A startup check of AITER's JIT cache (``ATOM_CHECK_AITER_JIT``, on by default).

AITER imports any ``module_*.so`` its JIT directory already holds without looking
at the sources, so a cache built before an AITER C++ / HIP change keeps running
the old code, with no error: an OPUS logits module built before it learned an
output argument silently never wrote that output. A module is reported when it is
older than its sources (the files its build lists, and the headers they include from
those files' directories; a header elsewhere, such as csrc/include, is not compared):
than the last commit that touched them in the AITER git checkout, or, for a source
with uncommitted changes, than that file's mtime alone. A commit dates a source, not
its arrival: a module built before a pull brought in a commit made earlier than the
build is not reported (file mtimes would catch it, but would flag every module of a
JIT dir older than a fresh clone). A clean source whose mtime is older than its commit
(built, then committed; a shallow update that left it alone) is dated by that mtime.
Read-only: only the build entries' `srcs` are evaluated, nothing is rebuilt, moved or
changed. An AITER without a git checkout (installed in an image) is not checked. A
module with a source git cannot date (git-ignored, in a submodule such as
composable_kernel, or outside the checkout), or whose build runs a generator
(``blob_gen_cmd``), whose output is not dated, is reported when a dated source shows
it stale, and is otherwise not checked.
Listing the modules' sources and the three git calls for all of them share a time
budget; what it leaves unchecked is counted in the summary log line.
"""

import datetime
import glob
import logging
import os
import re
import subprocess
import time

logger = logging.getLogger("atom")

_INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]([^>"]+)[>"]', re.MULTILINE)
BUDGET_S = 10.0  # the listing and the three git calls


def _git(root, args, deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("AITER JIT check: time budget spent")
    out = subprocess.run(
        # trusted for this read only: a bind-mounted checkout may have another owner
        ["git", "-c", f"safe.directory={os.path.realpath(root)}", "-C", root, *args],
        capture_output=True,
        text=True,
        timeout=left,
        check=False,
        # read-only: `git status` would otherwise refresh and rewrite the index
        env=dict(os.environ, GIT_OPTIONAL_LOCKS="0"),
    )
    if out.returncode:
        logger.debug("AITER JIT check: git %s failed: %s", args[0], out.stderr.strip())
        return None
    return out.stdout


def _sources(srcs):
    """The paths in `srcs`, on disk or not (git dates a deleted file by its last commit,
    and has no date for one in an absent submodule), and the files they `#include`
    (and those include, and so on) found in the directory of a listed file."""
    paths = set(map(os.path.realpath, srcs))
    dirs = {os.path.dirname(p) for p in paths if os.path.isfile(p)}
    todo = [p for p in paths if os.path.isfile(p)]
    while todo:
        with open(todo.pop(), errors="ignore") as f:
            names = _INCLUDE.findall(f.read())
        for d in dirs:
            for n in names:
                h = os.path.realpath(os.path.join(d, n))
                if h not in paths and os.path.dirname(h) in dirs and os.path.isfile(h):
                    paths.add(h)
                    todo.append(h)
    return paths


def stale_modules(jit_dir, root, srcs_of, generated=(), budget=BUDGET_S):
    """`(stale, checked, total)`: `stale` the (name, the .so's mtime, its sources'
    newest time) of every ``module_*.so`` in `jit_dir` older than its sources in the
    git checkout `root` -- a source's time is its last commit's (its mtime if older),
    or its mtime alone where it has uncommitted changes; `checked` how many of the
    `total` modules were compared. `srcs_of(name)`: the module's source paths, None if
    unknown. A module with a source git has no date for, or one named in `generated`
    (built from a generator's output too), is checked only when it is stale. The
    listing and the git calls stop at `budget` seconds; comparing their output does
    not."""
    deadline = time.monotonic() + budget
    sos = sorted(glob.glob(os.path.join(jit_dir, "module_*.so")))
    modules = {}  # name -> (.so path, its sources and the headers they include)
    for so in sos:
        if time.monotonic() > deadline:
            return [], 0, len(sos)
        name = os.path.basename(so)[: -len(".so")]
        paths = _sources(srcs_of(name) or ())
        if paths:
            modules[name] = (so, paths)
    if not modules:
        return [], 0, len(sos)
    try:
        top = _git(root, ["rev-parse", "--show-toplevel"], deadline)
        if top is None:  # no git checkout: nothing to compare with
            return [], 0, len(sos)
        top = os.path.realpath(top.strip())
        # a path outside the checkout would fail the one `git log` for all of them;
        # git has no date for it, so its module is not checked
        every = sorted(
            {p for _, ps in modules.values() for p in ps if p.startswith(top + os.sep)}
        )
        if not every:
            return [], 0, len(sos)
        # newest commit time of each path (a file, or a directory: any file under it)
        log = _git(
            root, ["log", "--format=%x00%ct", "--name-only", "--", *every], deadline
        )
        status = _git(
            root,
            ["status", "--porcelain", "--untracked-files=all", "--", *every],
            deadline,
        )
    except (TimeoutError, subprocess.TimeoutExpired):
        return [], 0, len(sos)
    if log is None or status is None:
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
        times = []
        for f, t in committed.items():
            if f == rel or f.startswith(rel + "/"):
                p = os.path.join(top, f)
                # on disk: its mtime where older (built, then committed, even in part;
                # a modified file is thus dated by its mtime alone); deleted: its commit
                times.append(min(t, os.path.getmtime(p)) if os.path.isfile(p) else t)
        dirty = [f for f in changed if f == rel or f.startswith(rel + "/")]
        times += [
            os.path.getmtime(os.path.join(top, f))
            for f in dirty
            if os.path.exists(os.path.join(top, f))
        ]
        return max(times, default=None)

    stale, checked = [], 0
    for name, (so, paths) in modules.items():
        times = [newest(p) for p in paths]
        dated = [t for t in times if t is not None]
        built, latest = os.path.getmtime(so), max(dated, default=0)
        if latest > built:
            stale.append((name, built, latest))
        # a source git has no date for (ignored, in a submodule or outside), or a
        # generator's output, could be newer: not checked unless shown stale above
        elif None in times or name in generated:
            continue
        checked += 1
    return stale, checked, len(sos)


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
        root = os.path.dirname(os.path.dirname(here))  # the checkout's top
        with open(os.path.join(here, "optCompilerConfig.json")) as f:
            entries = json.load(f)
        no_gen = (None, "", "''", [])
        generated = {
            n for n, e in entries.items() if e.get("blob_gen_cmd") not in no_gen
        }

        def srcs_of(name):
            # a .so AITER's build config does not name (another tool's, a stale
            # name) is skipped
            if name not in entries:
                return None
            try:
                # only `srcs`, evaluated as AITER does: get_args_of_build evaluates
                # every field, and a generator's may write (its tuned tables)
                return [eval(s, vars(core)) for s in entries[name]["srcs"]]
            except Exception:  # a config entry it cannot resolve
                logger.debug("AITER JIT check: no sources for %s", name, exc_info=True)
                return None

        t0 = time.monotonic()
        stale, checked, total = stale_modules(jit_dir, root, srcs_of, generated)
    except Exception:  # a check must never stop a server
        logger.debug("AITER JIT check skipped", exc_info=True)
        return []
    logger.info(
        "AITER JIT check of %s: %d of %d modules checked (%d not: unknown, undated or "
        "generated sources, no git checkout or the %.0f s budget), %d older than their "
        "sources (headers outside the listed files' folders not compared), %.1f s",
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
            "it may run old code. Delete %s.so and %s to rebuild it (the build "
            "reuses that directory, and a changed header alone does not rebuild it), "
            "or use a fresh AITER_JIT_DIR.",
            name,
            utc(built),
            utc(changed),
            os.path.join(jit_dir, name),
            os.path.join(jit_dir, "build", name),
        )
    return [s[0] for s in stale]
