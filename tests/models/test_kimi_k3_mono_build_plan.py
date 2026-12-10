# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Kimi-K3 mono's build plan (``mono.build_plan.K3Plan``): a ``(rows, qlen)``
step names each mono layer's K1, each K2 and the DSA indexer where it serves,
each once; a step whose KDA stage does not fit the LDS is refused by name."""

from types import SimpleNamespace
from typing import NamedTuple

import pytest
from conftest import require_gpu_stack

require_gpu_stack("aiter")
pytest.importorskip("flydsl")

from atom.models.kimi_k3.mono.build_plan import K3Plan, k1_constants, k2_constants
from atom.models.kimi_k3.mono.config import layer_block
from atom.models.kimi_k3.mono.kda_plan import gemv_staging
from atom.models.kimi_k3.mono.kernels import layer as k2
from atom.models.kimi_k3.mono.kernels.attention import kda as k1
from atom.mono.runtime.consensus import MonoUnsupported


class _IxKey(NamedTuple):
    """An indexer build key as ``K3Plan`` reads it."""

    tokens: int
    qlen: int


def _plans(layers=6, w8=(False, False)):
    """Layer 0 on the production path, every 3rd an MLA layer running K2 alone,
    the rest KDA layers running both; ``w8``: K1's and K2's dense planes FP8."""
    plans = []
    w_in_s, w_o_s = (object() if w else None for w in w8)
    for i in range(layers):
        blocks, write_idx = layer_block(i)
        seam = SimpleNamespace(eps=1e-5, out_eps=1e-5)
        kda = SimpleNamespace(
            blocks=blocks, write_idx=write_idx, seam=seam, onorm_eps=1e-5,
            lower_bound=-5.0, w_in_s=w_in_s,
        )  # fmt: skip
        moe = SimpleNamespace(
            blocks=blocks, write_idx=write_idx, seam=seam, ln_eps=1e-5, w_o_s=w_o_s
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
    return plans


def _plan(replay_cap=0, indexer_keys=(), w8=(False, False)):
    plans = _plans(w8=w8)
    return K3Plan(
        k1_layers=k1_constants(plans),
        k2_layers=k2_constants(plans),
        state_len=3,
        state16=False,
        replay_cap=replay_cap,
        replay_window=6 if replay_cap else 0,
        diag=False,
        indexer_keys=indexer_keys,
    )


def test_a_step_names_each_mono_layers_k1_and_every_k2():
    plan = _plan()
    assert sorted(plan.k1_keys(8, 8)) == [1, 3, 4]
    assert sorted(plan.k2_keys(8)) == [1, 2, 3, 4, 5]
    keys = plan.kernels((8, 8))
    assert set(keys) == {*plan.k1_keys(8, 8).values(), *plan.k2_keys(8).values()}
    assert len(keys) == len(set(keys))
    assert all(
        k.tokens == 8 and k.qlen == 8 for k in keys if isinstance(k, k1.KdaPreBuild)
    )
    assert all(k.tokens == 8 for k in keys if isinstance(k, k2.K2Build))


@pytest.mark.parametrize("k2_w8", [False, True])
@pytest.mark.parametrize("k1_w8", [False, True])
def test_fp8_dense_planes_select_the_w8_builds(k1_w8, k2_w8):
    plan = _plan(w8=(k1_w8, k2_w8))
    assert {k.w8 for k in plan.k1_keys(8, 8).values()} == {k1_w8}
    assert {k.w8 for k in plan.k2_keys(8).values()} == {k2_w8}


@pytest.mark.parametrize("w8", [False, True])
def test_k1_keys_take_the_staging_of_their_shape(w8):
    """The lean staging at K4 batch 5 on bf16 only (``kda_plan.LEAN_STAGING``):
    the plan passes each step's rows, qlen and weights."""
    plan = _plan(w8=(w8, False))
    for rows, qlen in ((25, 5), (25, 1), (45, 5), (45, 9), (40, 5)):
        want = gemv_staging(rows, qlen, w8)
        for key in plan.k1_keys(rows, qlen).values():
            assert {f: getattr(key, f) for f in ("gemv_unit", "x_ahead")} == {
                "gemv_unit": want.get("gemv_unit", 2),
                "x_ahead": want.get("x_ahead", 1),
            }, (rows, qlen, w8)
    lean = plan.k1_keys(25, 5).values()
    assert {key.gemv_unit for key in lean} == ({2} if w8 else {1})


def test_the_indexer_is_named_only_on_the_steps_it_serves():
    served = _IxKey(tokens=6, qlen=6)
    plan = _plan(indexer_keys=(served,))
    assert plan.indexer_key(6, 6) is served
    assert served in plan.kernels((6, 6))
    assert plan.indexer_key(6, 1) is None
    assert served not in plan.kernels((6, 1))


def test_a_kda_stage_past_the_lds_refuses_its_step_by_name(monkeypatch):
    monkeypatch.setattr(k1, "lds_refusal", lambda key: "K1's KDA stage needs 1 B")
    with pytest.raises(MonoUnsupported, match="K1's KDA stage needs 1 B"):
        _plan(replay_cap=64).kernels((16, 8))


def test_the_plan_takes_its_key_derivation_once_a_step():
    plan = _plan()
    assert plan.k1_keys(4, 1) is plan.k1_keys(4, 1)
    with pytest.raises(TypeError):
        plan.k1_keys(4, 1)[1] = None
