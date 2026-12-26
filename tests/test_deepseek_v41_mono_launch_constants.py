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
from models.deepseek_v41 import ci_deploy

FIXTURE = Path(__file__).parent / "models" / "deepseek_v41" / "fixtures"
WIDTHS = (6, 12, 24, 30, 48)
# the served deployments whose selecting layers it checks
DEPLOYS = {name: ci_deploy.DEPLOYS[name] for name in ("tp8", "dep8")}


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            bp=load("atom.models.deepseek_v41.mono.build_plan"),
            kl=load("atom.models.deepseek_v41.mono.kernels.layer"),
            ip=load("atom.mono.dsa_indexer.plan"),
            runner=load("atom.models.deepseek_v41.mono.runner"),
            dr=load("atom.models.deepseek_v41.mono.draft_runner"),
            fp4_mfma=load("atom.model_ops.deepseek_v41.index_plane").FP4_MFMA,
            config=load("atom.config").get_hf_config(str(FIXTURE)),
        )


def _geometry(m, deploy: dict):
    """The pool the engine lays out for the deployment
    (``build_v41_pool_geometry``, the pool's one authority), not the plan's
    view of it."""
    d = ci_deploy.deploy(m, deploy)
    return m.bp.build_v41_pool_geometry(
        m.config, d.block_size, kv_dtype="fp8",
        speculative_tokens=d.num_speculative_tokens, index_fp4=True,
        index_layout=d.index_layout,
    )  # fmt: skip


def _tensor(*shape):
    return torch.zeros(shape or (1,), dtype=torch.int32)


def _selection_args(m, geometry, shape):
    """The runner's ``_selection_args`` for layer ``shape``, on stand-ins: the
    engine's pool and a step's PAGE tables a column a PAGE of the context
    (the attention builder's ``block_table_cols``)."""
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
    cache = SimpleNamespace(geometry=geometry, index_units=defaultdict(lambda: units))
    cols = -(-ci_deploy.MAX_MODEL_LEN // geometry.block_size)
    step = SimpleNamespace(block_tables=_tensor(4, cols), batch_ids=_tensor(4))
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
        geometry = _geometry(m, deploy)
        for draft in (False, True):
            plan = ci_deploy.plan(m, deploy, draft)
            for s in WIDTHS:
                if s > plan.max_rows or (plan.block_rows and s % plan.block_rows):
                    continue
                for shape, key, post in zip(
                    plan.layers, plan.layer_keys(s), plan.stage_post_keys(s)
                ):
                    if not shape.index_kind or not plan.fuses(s, shape, key):
                        continue
                    build = plan.layer_build(s, key, shape, post=post)
                    yield name, draft, s, geometry, shape, build


def test_every_fixed_index_argument_is_the_launchs(mods):
    kinds = set()
    for name, draft, s, geometry, shape, build in _cases(mods):
        fixed = mods.kl.index_constants(build)
        # the runner's ``_layer_args``: the selection's, the attention's PAGE
        # rows (``_attn_post_args``), then what the build never reads
        args = _selection_args(mods, geometry, shape)
        args["rows_per_page"] = geometry.rows_per_page(shape.ratio or 1)
        args.update(mods.kl.unread_index_args(build))
        # every argument the build fixes, none left out of the comparison
        got = {n: args[n] for n in fixed}
        assert got == fixed, (name, draft, s, shape.layer_id, build.index_kind)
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
        index_cache_dtype="fp4",
        index_cache_layout=mods.fp4_mfma,
        enable_expert_parallel=ranks.get("ep_on", False),
        kv_cache_dtype="fp8",
        max_model_len=1 << 20,
        kv_cache_block_size=128,
        speculative_config=SimpleNamespace(num_speculative_tokens=spec),
        dspark=SimpleNamespace(confidence_schedule=False),
    )
    deploy = mods.runner.engine_deploy(engine, ranks.get("mega", False))
    pool = mods.bp.deploy_pool(mods.config, deploy)
    for of in (mods.bp.of_target_config, mods.bp.of_draft_config):
        plan = of(mods.config, deploy)
        assert (plan.page_tokens, plan.ring_slots, plan.compress_ring) == pool
    assert pool[1] > pool[0] and deploy.num_speculative_tokens == spec


def test_the_draft_runners_head_args_are_the_heads_abi(mods):
    """`DraftMonoRunner._bind_head`'s arguments: every ABI one the runner owns
    (not the anchor or the peer buffer's, set at the call); the race build's
    own (`dh.RACE_ARGS`) are bound per sampling (`_race_head_args`)."""
    dh, ns, t = mods.dr.dh, SimpleNamespace, torch.zeros
    w = lambda *shape: ns(weight=t(*shape))
    markov = ns(markov_w1=w(64, 8), markov_w2=w(64, 8))
    layer = ns(norm=w(32), markov_head=markov, confidence_head=ns(proj=w(1, 40)))
    me = ns(heads={2: None}, scratch=t(1), plan=ns(max_rows=12), gates_ffn=(t(1),) * 3)
    me.res_ffn = me.ffn_out = t(1)
    mods.dr.DraftMonoRunner._bind_head(me, ns(head=w(64, 32), mtp=[layer]))
    assert set(me.head_args) == set(dh.ABI.names) - {"anchor", "sym", "peers", "rank"}
    assert not set(me.head_args) & set(dh.RACE_ARGS)
