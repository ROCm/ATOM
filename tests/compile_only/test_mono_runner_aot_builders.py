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
And their caches and the V4.1 indexer's: each holds every file its builds
import, and builds a key into an empty cache (tests/mono_aot_cache_checks.py).
Needs FlyDSL (the builders' imports); the host tests are in
tests/test_mono_aot_keys.py."""

import pickle
from dataclasses import replace
from types import SimpleNamespace

import pytest
from mono_aot_cache_checks import builds, reached_files, run, sources

from atom.model_ops.indexer.layout import MFMA, PRESHUFFLE
from atom.models.deepseek_v41.mono import indexer_aot as v41_indexer_aot
from atom.models.deepseek_v41.mono.indexer_plan import KeyPlan
from atom.models.kimi_k3.mono import runner_aot as k3_aot
from atom.models.kimi_k3.mono.build_plan import (
    K3Plan,
    MlaPrepConstants,
    k1_constants,
    k2_constants,
)
from atom.models.kimi_k3.mono.config import MAX_ROWS, layer_block
from atom.models.minimax_m3.mono import runner_aot as m3_aot
from atom.models.minimax_m3.mono.build_plan import M3Plan
from atom.models.minimax_m3.mono.config import TP, IndexHeads
from atom.mono.dsa_indexer import build
from atom.mono.dsa_indexer import runner_aot as dsa_aot
from atom.mono.dsa_indexer.build import IxBuild
from atom.mono.dsa_indexer.plan import IndexerShape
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


def _k3_plan(w8: bool, folds: bool) -> K3Plan:
    """tests/compile_only/models/test_kimi_k3_mono_build_plan.py's: layer 0
    on the production path, every 3rd an MLA layer running K2 alone, the
    rest KDA layers running both; ``w8`` the dense planes FP8. ``folds``: the
    MLA folds a bound runner adds (``folds.MlaFolds._fold_constants``), an
    MLA layer's K2 running its attention tail and the layer before it the
    MLA layer's prep (``kernels/layer_folds.py``)."""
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
    k2_layers = k2_constants(plans)
    if folds:
        k2_layers = tuple(
            replace(
                c,
                mla_post=c.layer_id % 3 == 2,
                mla_prep=_mla_prep(c.layer_id + 1) if c.layer_id % 3 == 1 else None,
            )
            for c in k2_layers
        )
    return K3Plan(
        k1_layers=k1_constants(plans),
        k2_layers=k2_layers,
        state_len=3,
        state16=False,
        replay_cap=0,
        replay_window=0,
        diag=False,
        indexer_keys=(),
    )


def _mla_prep(layer_id: int) -> MlaPrepConstants:
    return MlaPrepConstants(
        nblocks=layer_block(layer_id)[0],
        eps=1e-5,
        out_eps=1e-5,
        qa_eps=1e-6,
        kva_eps=1e-6,
        rope_neox=False,
        rope_maxpos=4096,
    )


def _k3_keys() -> list:
    """Plain decode and a 3-draft verify, at every width the runner takes,
    with and without the MLA folds."""
    steps = [(rows, q) for q in (1, 4) for rows in range(q, MAX_ROWS + 1, q)]
    return [
        key
        for w8 in (False, True)
        for folds in (False, True)
        for key in aot_keys.step_keys(
            aot_keys._served(_k3_plan(w8, folds).kernels), steps
        )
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
    assert kinds - set(run(REGISTERED, *module.BUILDERS)) == set()


@pytest.mark.parametrize("module, keys_of, bound, named", CASES[:2])
def test_every_key_crosses_to_the_build_process(module, keys_of, bound, named):
    job = {"spec": module.KERNELS, "keys": list(dict.fromkeys(keys_of()))}
    assert run(BUILD_PROCESS, data=pickle.dumps(job)) == []


def _shape(q_lora=2048, cache="fp8") -> IndexerShape:
    """tests/test_dsa_indexer_plan.py's indexer shapes."""
    return IndexerShape(
        32,
        128,
        2048,
        q_lora,
        "bf16",
        cache,
        64 if cache == "fp4" else 128,
        64 if q_lora == 2048 else 0,
        cache_layout=MFMA if cache == "fp4" else PRESHUFFLE,
    )


def _dsa_keys() -> list:
    """A bound indexer's keys: FP4 over a replicated cache, FP8 over DCP."""
    return [
        IxBuild(_shape(1536, "fp4"), 8, 1, 8192, replicated=True),
        IxBuild(_shape(), 64, 8, 163840),
    ]


def _v41_indexer_keys() -> list:
    """The V4.1 indexer's keys at TP1 (tests/test_deepseek_v41_mono_indexer_aot.py's
    plan), every kind, at a few widths."""
    plan = KeyPlan(
        rows=build.MAX_ROWS,
        world=1,
        dpa=False,
        bound_max=8192,
        full_ratio=None,
        local=False,
        bucketed=False,
        hidden=5120,
        query_rank=1280,
    )
    return v41_indexer_aot.preload_keys(plan, (1, 8))


def _first(keys, kind: str):
    return next(key for key in keys if type(key).__name__ == kind)


# a cache, the modules its builder imports, its keys, and the type of the
# key built (one of the quickest, seconds)
CACHES = [
    pytest.param(k3_aot.KERNELS, k3_aot.BUILDERS, _k3_keys, "K2Build", id="k3"),
    pytest.param(m3_aot.KERNELS, m3_aot.BUILDERS, _m3_keys, "DensePostBuild", id="m3"),
    pytest.param(
        dsa_aot.KERNELS, dsa_aot.BUILDERS, _dsa_keys, "IxBuild", id="dsa_indexer"
    ),
    pytest.param(
        v41_indexer_aot.KERNELS,
        ("atom.mono.dsa_indexer.kernel",),
        _v41_indexer_keys,
        "IndexerBuild",
        id="v41_indexer",
    ),
]


@pytest.mark.parametrize("cache, modules, keys_of, built", CACHES)
def test_a_cache_holds_every_file_its_builds_import(cache, modules, keys_of, built):
    """A file the builders or their launchers import outside the cache's
    sources (``build_key.import_closure``) would let an edit there load the
    stale entry: the constants every mono kernel bakes from ``model_ops``
    (``mono/device/mx.py``'s) among them, aiter's FlyDSL helpers the kernels
    are traced with (``mono/device/lane_max.py``'s ``dpp_utils``, MiniMax-M3's
    activation and index-score helpers), and Kimi-K3's MLA folds, which its
    K2 builder imports when it builds one."""
    reached = reached_files(cache, modules, keys_of())
    assert any(f.endswith("blockscale_kernels/quantization.py") for f in reached)
    aiter_kernels = {
        f.rpartition("/")[2] for f in reached if "/aiter/ops/flydsl/kernels/" in f
    }
    assert "dpp_utils.py" in aiter_kernels
    m3_helpers = {"act.py", "minimax_m3_index_score.py", "sparse_pa_nvfp4_common.py"}
    assert (m3_helpers <= aiter_kernels) == (cache is m3_aot.KERNELS)
    folds = any(f.endswith("kimi_k3/mono/kernels/layer_folds.py") for f in reached)
    assert folds == (cache is k3_aot.KERNELS)
    assert reached - sources(cache) == set()


@pytest.mark.parametrize("cache, modules, keys_of, built", CACHES)
def test_a_cache_builds_a_key_into_an_empty_cache(
    cache, modules, keys_of, built, tmp_path, monkeypatch
):
    """The preloader's build process builds a key: aiter refuses one whose
    sources read a variable the cache does not declare
    (``test_a_source_reading_an_undeclared_variable_fails_the_build``)."""
    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path))
    assert builds(cache, _first(keys_of(), built))


def test_a_source_reading_an_undeclared_variable_fails_the_build(tmp_path, monkeypatch):
    reads = tmp_path / "reads_env.py"
    reads.write_text('import os\n\nX = os.environ.get("ATOM_MONO_AOT_UNDECLARED")\n')
    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path / "cache"))
    cache = replace(m3_aot.KERNELS, sources=(*m3_aot.KERNELS.sources, str(reads)))
    key = _first(_m3_keys(), "DensePostBuild")
    assert not builds(cache, key)
    assert builds(replace(cache, env=(*cache.env, "ATOM_MONO_AOT_UNDECLARED")), key)
