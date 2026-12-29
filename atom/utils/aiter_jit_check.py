# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2025, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2025 ATOM Project Contributors

"""A startup check of AITER's JIT cache (``ATOM_CHECK_AITER_JIT``, on by default).

AITER imports any ``module_*.so`` its JIT directory already holds without looking
at the sources, so a cache built before an AITER C++ / HIP change keeps running
the old code, with no error: an OPUS logits module built before it learned an
output argument silently never wrote that output. A module older than the last
commit of the AITER checkout that touched its sources (the files its build
lists, and the headers beside them) is reported. Read-only: nothing is rebuilt,
moved or changed; without a git checkout of AITER nothing is reported.
"""

import datetime
import glob
import logging
import os
import subprocess

logger = logging.getLogger("atom")

_HEADERS = (".h", ".hpp", ".cuh", ".inc")


def stale_modules(jit_dir, root, srcs_of):
    """(name, the .so's mtime, the newest commit time of its sources) of every
    ``module_*.so`` in `jit_dir` older than its sources' last commit in the git
    checkout `root`. `srcs_of(name)`: the module's source paths, None if unknown."""
    stale = []
    for so in sorted(glob.glob(os.path.join(jit_dir, "module_*.so"))):
        name = os.path.basename(so)[: -len(".so")]
        paths = set()
        for src in srcs_of(name) or ():
            if os.path.isdir(src):
                paths.add(src)
            elif os.path.isfile(src):
                paths.add(src)
                d = os.path.dirname(src)
                paths.update(
                    os.path.join(d, f) for f in os.listdir(d) if f.endswith(_HEADERS)
                )
        if not paths:
            continue
        log = subprocess.run(
            ["git", "-C", root, "log", "-1", "--format=%ct", "--", *sorted(paths)],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        changed = log.stdout.strip()
        built = os.path.getmtime(so)
        if log.returncode == 0 and changed and int(changed) > built:
            stale.append((name, built, int(changed)))
    return stale


def check_aiter_jit():
    """Warns once about every stale AITER JIT module; returns their names."""
    try:
        from aiter.jit import core

        jit_dir = os.environ.get("AITER_JIT_DIR") or os.path.dirname(core.__file__)
        root = os.path.dirname(os.path.dirname(os.path.abspath(core.__file__)))

        def srcs_of(name):
            try:
                return core.get_args_of_build(name)["srcs"]
            except Exception:  # noqa: BLE001 -- not a module of AITER's build config
                return None

        stale = stale_modules(jit_dir, root, srcs_of)
    except Exception as e:  # noqa: BLE001 -- a check must never stop a server
        logger.debug("AITER JIT check skipped: %r", e)
        return []

    def utc(t):
        return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%MZ"
        )

    for name, built, changed in stale:
        logger.warning(
            "AITER JIT module %s was built %s, before the last AITER commit to its "
            "sources (%s): it may run old code. Delete %s.so (or set AITER_REBUILD=1) "
            "to rebuild it, or use a fresh AITER_JIT_DIR.",
            name,
            utc(built),
            utc(changed),
            os.path.join(jit_dir, name),
        )
    return [s[0] for s in stale]
