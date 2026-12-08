# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The indexer arguments a V4.1 mono build fixes against what the runner
passes for them, on the CPU lane: for every selecting layer of a served
deployment (TP8, DEP8; target and DSpark draft) at the widths the plan runs,
``V41MonoDecodeRunner._selection_args`` -- driven on stand-ins for the runner,
its cache and its step -- with what the build never reads
(``layer.unread_index_args``, as ``_layer_args`` adds it) gives each argument
the layer kernel's build fixes (``layer.index_constants``) the build's value,
the comparison the runner asserts at launch (``_layer_args``): a constant the
build fixes never disagrees with the launch's argument.

The DSpark draft's plan holds no selecting layer (its runner,
``DraftMonoRunner``, packs through these same methods): its plans add no case.

Nothing is compiled: the plans' keys derive from the fixture config alone
(``aiter_stub``), the stand-ins hold CPU tensors for the pointers.
"""

from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

FIXTURE = Path(__file__).parent / "models" / "deepseek_v41" / "fixtures"
WIDTHS = (6, 12, 24, 30, 48)
DEPLOYS = {
    "tp8": {"tp": 8},
    "dep8": {"tp": 1, "dp": 8, "ep_on": True, "mega": True},
}


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            bp=load("atom.models.deepseek_v41.mono.build_plan"),
            kl=load("atom.models.deepseek_v41.mono.kernels.layer"),
            ip=load("atom.models.deepseek_v41.mono.index_plan"),
            runner=load("atom.models.deepseek_v41.mono.runner"),
            fp4_mfma=load("atom.model_ops.deepseek_v41.index_plane").FP4_MFMA,
            config=load("atom.config").get_hf_config(str(FIXTURE)),
        )


def _plan(m, deploy: dict, draft: bool):
    """The CI deployment's target (or DSpark draft) plan over the fixture."""
    d = m.bp.Deploy(
        kv_fp8=True, index_fp4=True, index_layout=m.fp4_mfma,
        max_model_len=1 << 20, aux_ids=tuple(m.config.dspark_target_layer_ids),
        num_speculative_tokens=m.config.dspark_block_size, **deploy,
    )  # fmt: skip
    of = m.bp.of_draft_config if draft else m.bp.of_target_config
    return of(m.config, d).with_scratch_placed()


def _tensor(*shape):
    return torch.zeros(shape or (1,), dtype=torch.int32)


def _selection_args(m, plan, shape, build):
    """The runner's ``_selection_args`` for layer ``shape`` (its layer kernel
    ``build``), on stand-ins: the step's tables as wide as the plan's, the
    index blocks a PAGE as the build's."""
    per_page = build.index_page_rows // m.ip.BLOCK_ROWS
    units = SimpleNamespace(layout=m.fp4_mfma, values=_tensor(), scales=_tensor())
    me = SimpleNamespace(
        no_selection=_tensor(), ilog=_tensor(), ibmax=_tensor(),
        walk_plans=defaultdict(_tensor), iq_scale=_tensor(), iq=_tensor(),
        iw=_tensor(), isel=defaultdict(_tensor), icand=_tensor(),
        irow=defaultdict(_tensor), ixsel=_tensor(), index_fp4=True,
        index_layout=m.fp4_mfma, bounds={},
        _selection_bound=lambda spec, step: _tensor(),
        candidate_table=[_tensor(4, m.ip.TOPK_BLOCKS)],
    )  # fmt: skip
    cache = SimpleNamespace(
        geometry=SimpleNamespace(index_blocks_per_page=lambda ratio: per_page),
        index_units=defaultdict(lambda: units),
    )
    step = SimpleNamespace(
        block_tables=_tensor(4, plan.table_cols), batch_ids=_tensor(4)
    )
    kind = shape.index_kind
    spec = SimpleNamespace(
        layer_id=shape.layer_id, ratio=shape.ratio, kv_owner=shape.layer_id,
        candidate_source=0 if kind == m.kl.INDEX_REINDEX else None,
        produces_candidates=kind == m.kl.INDEX_PRODUCER,
    )  # fmt: skip
    attn = SimpleNamespace(indexer=object())
    return m.runner.V41MonoDecodeRunner._selection_args(me, spec, attn, cache, step)


def _cases(m):
    """(deployment, draft, width, layer shape, its layer kernel build) of every
    selecting layer the plans fuse."""
    for name, deploy in DEPLOYS.items():
        for draft in (False, True):
            plan = _plan(m, deploy, draft)
            for s in WIDTHS:
                if s > plan.max_rows or (plan.block_rows and s % plan.block_rows):
                    continue
                for shape, key, post in zip(
                    plan.layers, plan.layer_keys(s), plan.stage_post_keys(s)
                ):
                    if not shape.index_kind or not plan.fuses(s, shape, key):
                        continue
                    build = plan.layer_build(s, key, shape, post=post)
                    yield name, draft, s, plan, shape, build


def test_every_fixed_index_argument_is_the_launchs(mods):
    kinds = set()
    for name, draft, s, plan, shape, build in _cases(mods):
        fixed = mods.kl.index_constants(build)
        # the runner's ``_layer_args``: the selection's, then what the build
        # never reads
        args = _selection_args(mods, plan, shape, build)
        args.update(mods.kl.unread_index_args(build))
        got = {n: args[n] for n in fixed if n in args}
        want = {n: fixed[n] for n in got}
        assert got == want, (name, draft, s, shape.layer_id, build.index_kind)
        kinds.add((name, build.index_kind))
    # every deployment's selecting kinds were checked
    for name in DEPLOYS:
        assert {k for n, k in kinds if n == name} >= {
            mods.kl.INDEX_REINDEX,
            mods.kl.INDEX_PRODUCER,
            mods.kl.INDEX_FULL,
        }, (name, kinds)


@pytest.mark.parametrize("name", DEPLOYS)
def test_the_target_and_the_draft_fix_the_engines_pool(mods, monkeypatch, name):
    """Both runners' plans come from one engine deployment (``runner.engine_deploy``),
    so the pool their builds fix -- PAGE, the window ring with the drafted
    rows, the compressor ring -- is the engine's (``StepPlan.pool_refusal``
    of the cache the engine lays out)."""
    ranks = DEPLOYS[name]
    tp, dp = ranks["tp"], ranks.get("dp", 1)
    monkeypatch.setattr(mods.runner, "deploy_ranks", lambda: (tp, dp))
    spec = mods.config.dspark_block_size
    engine = SimpleNamespace(
        index_cache_dtype="fp4", index_cache_layout=mods.fp4_mfma,
        enable_expert_parallel=ranks.get("ep_on", False), kv_cache_dtype="fp8",
        max_model_len=1 << 20, kv_cache_block_size=128,
        speculative_config=SimpleNamespace(num_speculative_tokens=spec),
    )  # fmt: skip
    deploy = mods.runner.engine_deploy(engine, ranks.get("mega", False))
    pool = mods.bp.deploy_pool(mods.config, deploy)
    for of in (mods.bp.of_target_config, mods.bp.of_draft_config):
        plan = of(mods.config, deploy)
        assert (plan.page_tokens, plan.ring_slots, plan.compress_ring) == pool
    assert pool[1] > pool[0] and deploy.num_speculative_tokens == spec
