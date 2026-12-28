# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The K3 mono decode's plain-Python decisions held against the kernel modules'
own constants: the TP shard, the block's thread budget, the K1 LDS refusal
and the K2 MLA post fold's width. The kernel modules import FlyDSL and AITER;
the decisions themselves are pinned in tests/models/test_kimi_k3_mono_plan.py.
"""

from dataclasses import replace

import pytest

from atom.models.kimi_k3.mono.config import ATTN_RES_BLOCK, HEAD_DIM, HIDDEN, Dims


def test_tp8_shard_matches_the_kernel_constants():
    """The one place the widths are derived, against the ones K1 bakes."""
    from atom.models.kimi_k3.mono.kernels.attention import kda

    d = Dims(8)
    assert (d.heads, d.proj, d.qkv) == (kda.NH, kda.PROJ, kda.QKV)
    assert (d.fused, d.nproj) == (kda.FUSED, kda.NPROJ)
    assert kda.HIDDEN == HIDDEN and kda.HD == HEAD_DIM
    # the fused hidden projection is [q | k | v | g | beta | f_a], which is the
    # order KimiKDAAttention.process_weights_after_loading builds
    assert kda.G2_0 == 3 * d.proj
    assert kda.BETA_0 == 4 * d.proj
    assert kda.FA_0 == kda.BETA_0 + d.heads
    assert kda.FA_0 + HEAD_DIM == d.fused


def test_tp8_moe_widths_match_the_kernel_constants():
    from atom.models.kimi_k3.mono.kernels.stages import moe

    d = Dims(8)
    assert (d.inter, d.sh_inter, d.up_n) == (moe.RI, moe.SI, moe.UP_N)


# --------------------------------------------------- the block's thread budget
# The kernels build for at most 16 rows (``layer.build``'s assert). A stage that
# covers its work in a single pass over the block is only correct while that
# work fits in ``THREADS`` threads -- past that it silently computes the first
# ``THREADS`` items and leaves the rest of the step uncomputed, which is what
# made a 16-row step answer rows 8-15 with garbage. These are the single-pass
# stages and what each one has to cover.
BUILD_ROWS = (8, 16)


def _single_pass_items(s: int) -> dict[str, int]:
    from atom.models.kimi_k3.mono.kernels.attention import back, kda
    from atom.models.kimi_k3.mono.kernels.stages import moe

    ns = ATTN_RES_BLOCK + 1  # the most sources an AttnRes seam ever mixes
    return {
        "kda.stage_mix mix": s * kda.QC,
        "kda.stage_mix weights": s * (ns + 1),
        "kda.stage_mix msq fan-in": 8 * s,
        "kda.gemv_finish": s * kda.ROWS,
        "back.stage_o": s * (back.ROWS // 2),
        "moe.load_route route": s * 2 * moe.TOPK,
        "moe.load_route flags": s * moe.TOPK,
        "moe.stage_ug epilogue": s * 32,
        "moe.early_out": s * moe.ROWS,
        "moe.stage_down fold": s * (moe.ROWS // 2),
        "moe.stage_sdown": s * (moe.ROWS // 2),
        "moe.stage_up": s * (moe.ROWS // 2),
    }


@pytest.mark.parametrize("rows", BUILD_ROWS)
def test_single_pass_stages_fit_the_block(rows):
    """Raising the row cap past these is not a constant change: each name here
    has to become a strided pass first."""
    from atom.mono.plan.execution import THREADS

    over = {n: v for n, v in _single_pass_items(rows).items() if v > THREADS}
    assert not over, f"{rows} rows: single-pass stages past {THREADS} threads: {over}"


@pytest.mark.parametrize("rows", BUILD_ROWS)
def test_the_per_128_column_stages_must_stride(rows):
    """``back.stage_reduce``, ``moe.stage_lnorm`` and ``moe.stage_reduce`` each
    own 128 columns and give a thread to every (token, column pair), so they
    have ``s * 64`` items -- over the block from 9 rows on. They are strided for
    that reason; this pins the arithmetic so the loops are not 'simplified' back
    into a single pass."""
    from atom.models.kimi_k3.mono.kernels.attention import kda
    from atom.mono.plan.execution import THREADS

    items = rows * (kda.COLS // 2)
    assert items == rows * 64
    assert (items > THREADS) == (rows > THREADS // 64)


def test_a_replay_buffer_too_long_for_the_lds_is_refused_by_name():
    """K1 stages a task's ReplaySSM records in LDS (``kda_lds_words``): the
    default cache_len fits; one long enough that the records pass the LDS is
    a named refusal (``lds_refusal``), not a failed compile."""
    from atom.models.kimi_k3.mono.kernels.attention import kda as k1

    def key(cap, window):
        return k1.KdaPreBuild(
            tokens=64,
            qlen=8,
            nblocks=2,
            delta=True,
            state_len=10,
            replay_cap=cap,
            replay_window=window,
        )

    assert k1.lds_refusal(key(0, 0)) == ""
    assert k1.lds_refusal(key(16, 8)) == ""
    why = k1.lds_refusal(key(128, 8))
    assert "ReplaySSM" in why and "cache_len 128" in why


def test_a_plan_folds_a_k2_s_mla_post_up_to_the_stage_s_width():
    from atom.models.kimi_k3.mono.build_plan import K2Constants, K3Plan
    from atom.models.kimi_k3.mono.kernels.stages import mla_post_plan

    post = K2Constants(
        layer_id=3,
        nblocks=2,
        eps=1e-5,
        out_eps=1e-5,
        ln_eps=1e-5,
        w8=False,
        mla_post=True,
    )
    plan = K3Plan(
        k1_layers=(),
        k2_layers=(post, replace(post, layer_id=4, mla_post=False)),
        state_len=10,
        state16=False,
        replay_cap=0,
        replay_window=0,
        diag=False,
    )
    rows = mla_post_plan.MAX_ROWS
    assert plan.k2_keys(rows)[3].mla_post and not plan.k2_keys(rows)[4].mla_post
    assert not plan.k2_keys(rows + 1)[3].mla_post
