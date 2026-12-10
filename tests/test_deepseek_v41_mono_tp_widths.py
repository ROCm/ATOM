# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""V4.1 mono's LDS at every TP size it serves: each buffer holds what the
kernels write into it, and every build fits a CU's LDS."""

import pytest
from conftest import require_gpu_stack

require_gpu_stack("flydsl")

from atom.models.deepseek_v41.mono.config import (
    MAX_MOE_BUILD_ROWS,
    MAX_ROWS,
    SUPPORTED_DPA,
    max_moe_rows,
)
from atom.models.deepseek_v41.mono.kernels import attn_post as k2a
from atom.models.deepseek_v41.mono.kernels import layer_post as k2
from atom.models.deepseek_v41.mono.kernels import moe as k2b
from atom.models.deepseek_v41.mono.kernels.dims import SHARED_INTER, Dims
from atom.models.deepseek_v41.mono.kernels.moe_shape import RouteShape
from atom.models.deepseek_v41.mono.kernels.peer_layout import peer_layout
from atom.mono.device.ops import lds_bytes
from atom.mono.plan.execution import LDS_BYTES

TPS = [2, 4, 8]
# target verify widths (1, 2, 4, 8 requests) and the draft's (2, 8 requests of
# 5 rows), each at either ug_groups its runner may build with
# (``build_plan.ug_groups_at``, the draft's runner too)
SHAPES = [
    (tokens, experts, topk, ug_groups)
    for tokens, experts, topk in (
        (6, 384, 6), (12, 384, 6), (24, 384, 6), (48, 384, 6),
        (10, 128, 3), (40, 128, 3),
    )
    for ug_groups in (1, 2)
]  # fmt: skip


def _timeline_bytes(lds: int, points: int) -> int:
    """``lds`` and a timeline build's stamp record beside it (the launch's
    ``Stamps``: an int64 a point, 16-byte aligned)."""
    return lds + -(-8 * points // 16) * 16


@pytest.mark.parametrize("tp", TPS)
def test_a_wave_scale_region_holds_a_down_round(tp):
    d = Dims(tp)
    block = k2b.down_scale_words(d)
    assert block >= d.down_scale_cols * 8  # a 32-row block, rounded
    assert k2b.down_wsl_words(d) >= k2b.DOWN_R_MAX * block
    assert k2b.UG_WSL_WORDS >= 256  # an ug batch


@pytest.mark.parametrize("tp", TPS)
@pytest.mark.parametrize("tokens, experts, topk, ug_groups", SHAPES)
def test_k2b_fits_a_cu(tp, tokens, experts, topk, ug_groups):
    rs = RouteShape(experts, topk, tokens, tp, ug_groups)
    lds = lds_bytes(k2b.moe_smem(tokens, rs))
    assert _timeline_bytes(lds, k2b.TL_POINTS) <= LDS_BYTES
    # load_smid_tile copies a token tile's MXFP8 shared intermediate into sxl
    offsets = k2b.stage_lds(tokens, rs)["offsets"]
    rows = min(tokens, 16)
    assert rows * rs.dims.sh_inter // 4 <= offsets["sxsl"] - offsets["sxl"]
    assert rows * rs.dims.sh_inter // 32 <= offsets["contrib"] - offsets["sxsl"]


@pytest.mark.parametrize("ep", SUPPORTED_DPA)
@pytest.mark.parametrize("experts, topk, ug_groups", [(384, 6, 2), (128, 3, 1)])
@pytest.mark.parametrize("rows", [6, 48, 49, 72])
def test_k2b_fits_a_cu_under_dp_attention(ep, experts, topk, ug_groups, rows):
    # the MoE runs every rank's rows, up to MAX_MOE_BUILD_ROWS: past MAX_ROWS in
    # one down call, by unit (contributions in device memory, not LDS)
    tokens = min(rows * ep, MAX_MOE_BUILD_ROWS)
    rs = RouteShape(experts, topk, tokens, 1, ug_groups, ep=ep)
    assert rs.down_one_call == (tokens > MAX_ROWS)
    lds = lds_bytes(k2b.moe_smem(tokens, rs))
    assert _timeline_bytes(lds, k2b.TL_POINTS) <= LDS_BYTES


@pytest.mark.parametrize("dp", SUPPORTED_DPA)
@pytest.mark.parametrize("experts, topk, ug_groups", [(384, 6, 2), (128, 3, 1)])
@pytest.mark.parametrize("rows", [6, 48, 49, 72])
def test_k2b_fits_a_cu_under_dp_attention_moe_tp(dp, experts, topk, ug_groups, rows):
    # the MoE TP over the DP ranks: every rank's rows at TP dp's widths, a
    # rank's own rows routed by it
    tokens = min(rows * dp, max_moe_rows(False))
    rs = RouteShape(experts, topk, tokens, dp, ug_groups, dp_attention=True)
    assert rs.dpa and rs.router_rows == tokens // dp
    lds = lds_bytes(k2b.moe_smem(tokens, rs))
    assert _timeline_bytes(lds, k2b.TL_POINTS) <= LDS_BYTES


@pytest.mark.parametrize("dp", SUPPORTED_DPA)
@pytest.mark.parametrize("ep", [False, True])
def test_dp_attention_ranks_tile_the_replicated_shared_expert(dp, ep):
    # under DP attention every rank holds the whole shared expert and reads
    # columns rank x sh_inter ..: the ranks' shares tile its row exactly, the
    # MoE TP over the DP ranks as much as expert parallel
    rs = RouteShape(384, 6, 6 * dp, 1 if ep else dp, ep=dp if ep else 1,
                    dp_attention=not ep)  # fmt: skip
    assert rs.dpa and rs.dims.dp_attention
    assert rs.dims.sh_inter * rs.dims.ranks == SHARED_INTER


@pytest.mark.parametrize("tp", TPS)
def test_shared_tasks_pair_into_quant_groups(tp):
    # smid_quant: an odd shared task quantizes its and the even task's 16 columns
    assert Dims(tp).shared_tasks % 2 == 0


@pytest.mark.parametrize("tp", TPS)
@pytest.mark.parametrize("tokens", [6, 12, 24, 48])
def test_k2a_fits_a_cu(tp, tokens):
    members = k2a.attn_post_smem(tokens, 1 << 20, Dims(tp))
    lds = lds_bytes(k2a.lds_union("K2aLds", members))
    assert _timeline_bytes(lds, k2a.TL_POINTS) <= LDS_BYTES


@pytest.mark.parametrize("ep", SUPPORTED_DPA)
@pytest.mark.parametrize("rows", [1, 6, 48])
def test_xrdy_holds_the_widest_moe_build_before_k2b(ep, rows):
    # XRDY's flags a MoE row: one size for every build, K2b's regions past it
    if rows * ep > MAX_MOE_BUILD_ROWS:
        with pytest.raises(AssertionError):
            k2.LayerPostBuild(tokens=rows, tp=1, ep=ep)
        return
    key = k2.LayerPostBuild(tokens=rows, tp=1, ep=ep)
    layout = k2.scratch_layout(key)
    assert layout["xrdy"][1] == k2.XRDY_BYTES >= key.moe_tokens * 8
    k2b_start = min(off for name, (off, _) in layout.items()
                    if name in k2b.scratch_layout(key.halves()[1]))  # fmt: skip
    assert sum(layout["xrdy"]) == k2.moe_base(key.halves()[0]) <= k2b_start


@pytest.mark.parametrize(("tp", "ep", "moe_tp"), [(4, 1, 1), (8, 8, 1), (1, 8, 1),
                                                  (1, 1, 4), (1, 1, 8)])  # fmt: skip
def test_a_layer_s_halves_lay_the_peer_buffer_out_as_the_layer(tp, ep, moe_tp):
    key = k2.LayerPostBuild(tokens=6, tp=tp, ep=ep, moe_tp=moe_tp)
    key_a, key_b = key.halves()
    assert key_b.peer == key.peer
    if key.dp_ranks == 1:
        # K2a in a launch of its own (TP only): the layer's offsets
        assert peer_layout(key_a.peer) == peer_layout(key.peer)
