# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The V4.1 runners' preloaded keys (``runner_aot.runner_keys`` at the
plan's widths, ``StepPlan.widths``) in their build process
(``aot_preload._build_main``), which imports ``runner_aot.BUILDERS`` and
unpickles the keys: a key that does not build there makes the runner trace
its step where it is created, at every start. Checked in processes of their
own (here every builder is imported already) over the fixture config's
target and DSpark draft plans, at the GPU plan tests' deployments and every
width each runs: ``BUILDERS`` alone register a builder for every key type,
and every key crosses and names its arguments. And the cache holds every
file the builds import, and builds a key into an empty cache
(tests/mono_aot_cache_checks.py). Needs FlyDSL (the builders' imports); the
host tests are in tests/test_mono_aot_keys.py."""

import pickle
import sys
import types
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from mono_aot_cache_checks import builds, reached_files, run, sources

from atom.config import get_hf_config
from atom.model_ops.deepseek_v41.index_plane import FP4_MFMA
from atom.model_ops.peer_embedding import peer_embedding_fits
from atom.models.deepseek_v41.mono import build_plan as bp
from atom.models.deepseek_v41.mono import runner_aot
from atom.mono.runtime import aot_keys

FIXTURE = Path(__file__).parents[1] / "models" / "deepseek_v41" / "fixtures"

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

# tests/gpu/models/deepseek_v41/test_mono_build_plan.py's deployments; the
# CI's (FP4 index, DSpark taps and drafted tokens) at TP8 and TP4
FP4 = {
    "kv_fp8": True,
    "index_fp4": True,
    "index_layout": FP4_MFMA,
    "max_model_len": 1 << 20,
}
TARGETS = [
    {"tp": 8, **FP4},
    {"tp": 4, **FP4},
    {"tp": 2, "check": True, "timeline": True, "max_model_len": 65536},
    {"tp": 4, "custom_gather": False, "debug": True, "max_model_len": 65536},
    {"tp": 1, "dp": 8, "ep_on": True, "mega": True, **FP4},
    {"tp": 1, "dp": 2, "kv_fp8": True, "max_model_len": 65536},
]
DRAFTS = [
    {"tp": 8, "kv_fp8": True},
    {"tp": 4, "kv_fp8": True},
    {"tp": 1, "dp": 8, "ep_on": True, "mega": True, "kv_fp8": True},
    {"tp": 2, "debug": True},
]


def _kind(key) -> str:
    return f"{type(key).__module__}.{type(key).__qualname__}"


def _widths(plan) -> list[int]:
    return plan.widths(range(1, plan.max_rows + 1))


class _VocabParallelEmbedding:
    """A loaded model's embedding: bf16 rows, vocab-parallel over the plan's
    TP ranks."""

    def __init__(self, tp_size: int) -> None:
        self.tp_size = tp_size
        self.weight = torch.empty(0, dtype=torch.bfloat16)


def _peer_embedding_fits(plan) -> bool:
    """``peer_embedding_fits`` of a loaded model of ``plan``'s deployment
    (``atom.model_ops.embed_head``, which needs a GPU to import, stood in)."""
    embed_head = types.ModuleType("atom.model_ops.embed_head")
    embed_head.VocabParallelEmbedding = _VocabParallelEmbedding
    model = types.SimpleNamespace(embed=_VocabParallelEmbedding(plan.tp))
    with pytest.MonkeyPatch.context() as mp:
        mp.setitem(sys.modules, embed_head.__name__, embed_head)
        return peer_embedding_fits(model, plan.tp, plan.dp)


def _preloaded(plan, widths) -> list:
    """The keys ``runner_aot.start`` preloads for ``plan`` at ``widths``,
    with the peer embedding where its group may read it
    (``_peer_embedding_fits``: TP > 1 without DP attention)."""
    keys_of = runner_aot.runner_keys(plan, _peer_embedding_fits(plan))
    return aot_keys.step_keys(aot_keys._served(keys_of), widths)


@pytest.fixture(scope="module")
def plans() -> list:
    """The target and DSpark draft plans at every deployment, with the
    lossless race off and on: on, the TP8 draft holds its head's race builds
    too (``StepPlan.draft_race_keys``, another ABI)."""
    config = get_hf_config(str(FIXTURE))
    taps = {
        "aux_ids": tuple(config.dspark_target_layer_ids),
        "num_speculative_tokens": config.dspark_block_size,
    }
    plans = []
    for lossless in ("0", "1"):
        with pytest.MonkeyPatch.context() as env:
            env.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", lossless)
            plans += [
                bp.of_target_config(config, bp.Deploy(**d, **taps)) for d in TARGETS[:2]
            ]
            plans += [bp.of_target_config(config, bp.Deploy(**d)) for d in TARGETS[2:]]
            plans += [bp.of_draft_config(config, bp.Deploy(**d)) for d in DRAFTS]
    assert any(plan.draft_race_keys for plan in plans)
    return plans


@pytest.fixture(scope="module")
def keys(plans) -> list:
    """The preloaders' keys at every deployment and width, each once."""
    held = {}
    for plan in plans:
        for key in _preloaded(plan, _widths(plan)):
            held.setdefault(key, None)
    return list(held)


def test_a_plans_widths_are_the_graph_rows_it_runs(plans):
    """``StepPlan.widths``: the graph rows within the plan's bound, each
    once, narrowest first; a DSpark draft's (``block_rows``) whole blocks,
    the widest step past the bound run at it."""
    target = next(plan for plan in plans if not plan.block_rows)
    draft = next(plan for plan in plans if plan.block_rows)
    rows = [96, 48, 12, 6, 6, 3, 0]
    assert replace(target, max_rows=48).widths(rows) == [3, 6, 12, 48]
    assert replace(draft, max_rows=40, block_rows=5).widths(rows) == [5, 10, 40]


def test_a_bound_runners_keys_are_preloaded(plans):
    """The keys a runner's ``StepKernels`` asks for once bound
    (``_bind_after_handshake``: its scratch placed, then the peer embedding
    bound where TP > 1 without DP attention, or not) are among its
    preloader's at every width: none is left to build at its first step."""
    for plan in plans:
        widths = _widths(plan)
        held = set(_preloaded(plan, widths))
        placed = plan.with_scratch_placed()
        bound = (True, False) if _peer_embedding_fits(plan) else (False,)
        for peer in bound:
            runner = replace(placed, embed_peer=peer)
            for w in widths:
                missing = {k for k in runner.kernels(w) if k is not None} - held
                assert not missing, (plan.tp, plan.dp, peer, w, missing)


def test_the_builders_register_every_key_type(keys):
    kinds = {_kind(key) for key in keys}
    names = {k.rsplit(".", 1)[1] for k in kinds}
    # the draft's head among them; not the LM head's, which preloads and gates
    # its own (``MonoLmHead.prepare``)
    assert "DraftHeadBuild" in names
    assert not names & {"PicksBuild", "RatioHeadBuild"}
    assert kinds - set(run(REGISTERED, *runner_aot.BUILDERS)) == set()


def test_every_key_crosses_to_the_build_process(keys):
    # last, a frozen key no module registers a builder for (a deployment):
    # the process tells it
    job = {"spec": runner_aot.KERNELS, "keys": [*keys, bp.Deploy(tp=1)]}
    failed = run(BUILD_PROCESS, data=pickle.dumps(job))
    assert failed[:-1] == []
    assert failed[-1:] and failed[-1].startswith("Deploy: TypeError")


def test_the_cache_holds_every_file_its_builds_import(keys):
    """A file the builders or their launchers import outside the cache's
    sources (``build_key.import_closure``) would let an edit there load the
    stale entry: the index cache layout (``model_ops/indexer/layout.py``,
    through ``mono/dsa_indexer/plan.py``) among them, and aiter's FlyDSL
    helpers the kernels are traced with (``dpp_utils``, through
    ``mono/device/lane_max.py``)."""
    reached = reached_files(runner_aot.KERNELS, runner_aot.BUILDERS, keys)
    assert any(f.endswith("model_ops/indexer/layout.py") for f in reached)
    assert any(f.endswith("aiter/ops/flydsl/kernels/dpp_utils.py") for f in reached)
    assert reached - sources(runner_aot.KERNELS) == set()


def test_the_cache_builds_a_key_into_an_empty_cache(keys, tmp_path, monkeypatch):
    """The preloader's build process builds a key (a column gather: seconds);
    a cache missing a variable its sources read would fail it
    (test_mono_runner_aot_builders.py)."""
    monkeypatch.setenv("AITER_FLYDSL_AOT_CACHE_DIR", str(tmp_path))
    gather = next(key for key in keys if type(key).__name__ == "ColGatherBuild")
    assert builds(runner_aot.KERNELS, gather)
