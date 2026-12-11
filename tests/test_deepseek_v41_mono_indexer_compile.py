# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Resource admission for FULL and candidate TP indexer kernels.

Compiled in a child process as the background build compiles them
(``aot_preload._spawn_build``: compile only, for a named gfx950 target, no GPU
needed). Needs aiter and FlyDSL (skipped where they are not installed, as in
the CPU CI lane)."""

import importlib.util
import json
import os
import subprocess
import sys

import pytest

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("aiter") is None
    or importlib.util.find_spec("flydsl") is None,
    reason="AITER and FlyDSL required to compile",
)

_CHILD = """
import dataclasses, json, sys
from atom.mono.dsa_indexer import build, kernel
from atom.mono.runtime.code_objects import launcher_resources
from atom.mono.runtime.compile import compile_only

world, rows, full = json.loads(sys.argv[1])
key = dataclasses.replace(
    build.IndexerBuild(8, 8320, fp4=True, mfma=False),
    tokens=rows, bound_max=163968, mfma=True, world=world,
)
if full:
    key = build.full_build(key, 2)
fn = kernel.build_indexer(key)
with compile_only():
    fn(*build.ABI.zeros())
print("RESOURCES " + json.dumps(launcher_resources(fn)))
"""


def _resources(world, rows, full):
    env = dict(
        os.environ,
        COMPILE_ONLY="1",
        AITER_AOT_REPLAY="1",
        GPU_ARCHS="gfx950",
        FLYDSL_GPU_ARCH="gfx950",
        ARCH="gfx950",
        CU_NUM="256",
    )
    out = subprocess.run(
        [sys.executable, "-c", _CHILD, json.dumps([world, rows, full])],
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=900,
    )
    lines = [x for x in out.stdout.splitlines() if x.startswith("RESOURCES ")]
    assert out.returncode == 0 and lines, out.stderr[-4000:]
    return json.loads(lines[-1][len("RESOURCES ") :])


def _fits(resources):
    return resources and all(
        r["scratch"] == 0 and r["lds"] <= 163840 for r in resources
    )


@pytest.mark.parametrize("world,rows", [(2, 1), (2, 48), (4, 12), (4, 48), (8, 48)])
def test_full_tp_binary_has_no_private_scratch(world, rows):
    assert _fits(_resources(world, rows, True))


@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize("rows", [48])
def test_long_fp4_tp_build_has_no_private_scratch(world, rows):
    assert _fits(_resources(world, rows, False))
