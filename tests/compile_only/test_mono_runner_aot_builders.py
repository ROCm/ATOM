# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3's, MiniMax-M3's and the standalone DSA indexer's preloaded keys in
their build process (``aot_preload._build_main``), as V4.1's
(test_deepseek_v41_mono_runner_aot.py): their ``BUILDERS`` imported alone,
in a process of their own, register a builder for every key type the
runner's plan names, and every key crosses to the process and names its
arguments. The plans' keys over their plan tests' constants; the DSA
indexer's, the bound indexers' (``dsa_indexer.build.IxBuild``), by type.
And every runner's cache, V4.1's too, declares each variable its sources
read: aiter's own check, which the host suite cannot import. Needs FlyDSL
(the builders' imports); the host tests are in tests/test_mono_aot_keys.py."""

import pickle
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from atom.models.deepseek_v41.mono import runner_aot as v41_aot
from atom.models.kimi_k3.mono import runner_aot as k3_aot
from atom.models.kimi_k3.mono.build_plan import K3Plan, k1_constants, k2_constants
from atom.models.kimi_k3.mono.config import MAX_ROWS, layer_block
from atom.models.minimax_m3.mono import runner_aot as m3_aot
from atom.models.minimax_m3.mono.build_plan import M3Plan
from atom.models.minimax_m3.mono.config import TP, IndexHeads
from atom.mono.dsa_indexer import runner_aot as dsa_aot
from atom.mono.dsa_indexer.build import IxBuild
from atom.mono.runtime import aot_keys

# the modules named (argv) imported alone: the key types they register
REGISTERED = """
import importlib, sys
from atom.mono.runtime import kernels
for name in sys.argv[1:]:
    importlib.import_module(name)
for kind in kernels._BINDINGS:
    print(f"{kind.__module__}.{kind.__qualname__}")
"""

# the build process up to its first build, on each key: the key unpickled,
# the builders' modules imported, its arguments named (``AotKernels.abi``)
BUILD_PROCESS = """
import pickle, sys
job = pickle.load(sys.stdin.buffer)
for key in job["keys"]:
    try:
        job["spec"].abi(key)
    except Exception as e:
        print(f"{type(key).__qualname__}: {e!r}")
"""


def _kind(kind: type) -> str:
    return f"{kind.__module__}.{kind.__qualname__}"


def _run(script: str, *args: str, data: bytes = b"") -> list[str]:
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


def _k3_plan(w8: bool) -> K3Plan:
    """tests/compile_only/models/test_kimi_k3_mono_build_plan.py's: layer 0
    on the production path, every 3rd an MLA layer running K2 alone, the
    rest KDA layers running both; ``w8`` the dense planes FP8."""
    scale = object() if w8 else None
    plans = []
    for i in range(6):
        blocks, write_idx = layer_block(i)
        seam = SimpleNamespace(eps=1e-5, out_eps=1e-5)
        kda = SimpleNamespace(
            blocks=blocks,
            write_idx=write_idx,
            seam=seam,
            onorm_eps=1e-5,
            lower_bound=-5.0,
            w_in_s=scale,
        )
        moe = SimpleNamespace(
            blocks=blocks, write_idx=write_idx, seam=seam, ln_eps=1e-5, w_o_s=scale
        )
        mla = i % 3 == 2
        plans.append(
            SimpleNamespace(
                layer_id=i,
                kda=None if mla or i == 0 else kda,
                moe=None if i == 0 else moe,
                mono=not (mla or i == 0),
            )
        )
    return K3Plan(
        k1_layers=k1_constants(plans),
        k2_layers=k2_constants(plans),
        state_len=3,
        state16=False,
        replay_cap=0,
        replay_window=0,
        diag=False,
        indexer_keys=(),
    )


def _k3_keys() -> list:
    """Plain decode and a 3-draft verify, at every width the runner takes."""
    steps = [(rows, q) for q in (1, 4) for rows in range(q, MAX_ROWS + 1, q)]
    return [
        key
        for w8 in (False, True)
        for key in aot_keys.step_keys(aot_keys._served(_k3_plan(w8).kernels), steps)
    ]


def _m3_keys() -> list:
    """FP8 and NVFP4 KV, with and without a mono dense prefix, at every
    width the dispatch routes to mono."""
    keys = []
    for nvfp4 in (False, True):
        for dense in ((1.702, 1.0, 7.0), None):
            plan = M3Plan(
                npes=TP,
                sm_scale=0.088,
                eps=1e-6,
                route_scale=2.5,
                shared_weight=0.75,
                swiglu_limit=7.0,
                init_blocks=1,
                local_blocks=2,
                index_heads=IndexHeads(TP, 1),
                index_topks=(True, False),
                timeline=False,
                debug=False,
                nvfp4=nvfp4,
                attn_mxfp8=True,
                fused_shared=True,
                dense_swiglu=dense,
            )
            keys += aot_keys.step_keys(plan.kernels, range(1, 13))
    return keys


CASES = [
    pytest.param(k3_aot, _k3_keys, (IxBuild,), {"KdaPreBuild", "K2Build"}, id="k3"),
    pytest.param(
        m3_aot, _m3_keys, (), {"K1Build", "K4Build", "DensePostBuild"}, id="m3"
    ),
    pytest.param(dsa_aot, list, (IxBuild,), set(), id="dsa_indexer"),
]


@pytest.mark.parametrize("module, keys_of, bound, named", CASES)
def test_the_builders_register_every_key_type(module, keys_of, bound, named):
    keys = keys_of()
    assert {type(key).__qualname__ for key in keys} == named
    kinds = {_kind(type(key)) for key in keys} | {_kind(kind) for kind in bound}
    assert kinds - set(_run(REGISTERED, *module.BUILDERS)) == set()


@pytest.mark.parametrize("module, keys_of, bound, named", CASES[:2])
def test_every_key_crosses_to_the_build_process(module, keys_of, bound, named):
    job = {"spec": module.KERNELS, "keys": list(dict.fromkeys(keys_of()))}
    assert _run(BUILD_PROCESS, data=pickle.dumps(job)) == []


RUNNER_CACHES = [v41_aot.KERNELS, k3_aot.KERNELS, m3_aot.KERNELS, dsa_aot.KERNELS]


@pytest.mark.parametrize("cache", RUNNER_CACHES, ids=lambda cache: cache.name)
def test_a_runner_cache_declares_every_variable_its_sources_read(cache):
    """aiter's cache refuses to build an entry whose sources read a variable
    it neither declares nor fingerprints (every build would fall back to the
    trace, logged): a new read under a runner's sources is declared in its
    ``runner_aot.ENV``. Here, not in the host suite, which has no aiter: a
    skip there let an undeclared read through."""
    from aiter.aot.flydsl import aot_cache

    files = []
    for source in cache.sources:
        root = Path(source)
        files += [root] if root.is_file() else sorted(root.rglob("*.py"))
    files = [str(f) for f in files]
    assert aot_cache._undeclared_env(files, cache.env) == []
