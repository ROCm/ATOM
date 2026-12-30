# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Checks of a mono runner's AOT cache (``aot_preload.AotKernels``) that need
the GPU stack, for the compile-only tests of the caches
(tests/compile_only/test_mono_runner_aot_builders.py,
tests/compile_only/test_deepseek_v41_mono_runner_aot.py):

- ``reached_files``: the files of the ``atom`` and ``aiter`` modules
  (``build_key.CLOSURE_PACKAGES``) the cache's builder modules and its keys'
  launchers import, recorded as the imports run in a process of its own,
  short of the host modules (``is_host_module``), as
  ``build_key.import_closure`` reads them from the text. A file it does not
  list is one an edit to would load a stale entry;
- ``builds``: a key built by the preloader's build process
  (``aot_preload._spawn_build``) into an empty cache, its verdict kept.
  aiter refuses to build an entry whose sources read a variable the cache
  does not declare, so the build fails there.
"""

import os
import pickle
import subprocess
import sys

from atom.mono.plan.build_key import CLOSURE_PACKAGES, is_host_module
from atom.mono.runtime import aot_preload

# The modules named (argv) imported and the launchers of the keys (stdin:
# pickled ``(spec, keys)``) built (``spec.build``), every import recorded as
# it runs (``__import__``, ``importlib.import_module``): "> importer
# imported" a line, then "= module file" for every ``atom`` and ``aiter``
# module loaded.
IMPORTS = """
import builtins, importlib, importlib.util, pickle, sys

edges = set()
real_import, real_import_module = builtins.__import__, importlib.import_module


def record(importer, package, name, level, fromlist):
    if level:
        name = importlib.util.resolve_name("." * level + name, package)
    edges.add((importer, name))
    edges.update((importer, f"{name}.{item}") for item in fromlist or () if item != "*")


def recorded_import(name, globals=None, locals=None, fromlist=(), level=0):
    caller = globals or {}
    record(caller.get("__name__", ""), caller.get("__package__"), name, level, fromlist)
    return real_import(name, globals, locals, fromlist, level)


def recorded_import_module(name, package=None):
    caller = sys._getframe(1).f_globals.get("__name__", "")
    level = len(name) - len(name.lstrip("."))
    record(caller, package, name[level:], level, ())
    return real_import_module(name, package)


builtins.__import__ = recorded_import
importlib.import_module = recorded_import_module
for name in sys.argv[1:]:
    importlib.import_module(name)
spec, keys = pickle.load(sys.stdin.buffer)
for key in keys:
    spec.build(key)
builtins.__import__, importlib.import_module = real_import, real_import_module
for importer, imported in sorted(edges):
    print(">", importer or "-", imported)
from atom.mono.plan.build_key import CLOSURE_PACKAGES
for name, module in sorted(sys.modules.items()):
    if name.partition(".")[0] in CLOSURE_PACKAGES and getattr(module, "__file__", None):
        print("=", name, module.__file__)
"""


def run(script: str, *args: str, data: bytes = b"") -> list[str]:
    """``script`` run in a process of its own: the lines it prints."""
    done = subprocess.run(
        [sys.executable, "-c", script, *args],
        input=data,
        capture_output=True,
        timeout=900,
        check=False,
    )
    assert done.returncode == 0, done.stderr.decode()[-4000:]
    return done.stdout.decode().splitlines()


def sources(spec) -> set[str]:
    """``spec``'s sources, each file's real path."""
    return {os.path.realpath(path) for path in spec.sources}


def reached_files(spec, modules, keys) -> set[str]:
    """The real paths of the ``atom`` and ``aiter`` modules
    (``build_key.CLOSURE_PACKAGES``) importing ``modules`` and building
    ``keys``' launchers (``spec.build``) reaches from ``modules``: each
    module, its packages, and the modules of those packages it imported,
    transitively, short of the host modules (``build_key.is_host_module``).
    Not through another package's (``torch`` imports ``__main__``)."""
    edges, files = {}, {}
    for line in run(IMPORTS, *modules, data=pickle.dumps((spec, list(keys)))):
        kind, *fields = line.split(" ")
        if kind == ">" and len(fields) == 2:
            edges.setdefault(fields[0], set()).add(fields[1])
        elif kind == "=" and len(fields) == 2:
            files[fields[0]] = os.path.realpath(fields[1])
    seen, todo = set(), list(modules)
    while todo:
        name = todo.pop()
        package = name.partition(".")[0]
        if name in seen or package not in CLOSURE_PACKAGES or is_host_module(name):
            continue
        seen.add(name)
        parts = name.split(".")
        todo += [".".join(parts[:i]) for i in range(2, len(parts))]
        todo += edges.get(name, ())
    return {files[name] for name in seen if name in files}


def builds(spec, key) -> bool:
    """Whether the preloader's build process (``aot_preload._spawn_build``)
    builds ``key`` into the cache under ``AITER_FLYDSL_AOT_CACHE_DIR`` and
    keeps its verdict."""
    child = aot_preload._spawn_build(spec, [key], 0)
    return (
        child.wait(timeout=900) == 0 and aot_preload._verdict_path(spec, key).exists()
    )
