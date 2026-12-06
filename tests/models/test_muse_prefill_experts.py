# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The MXFP4 expert-input gather and masked combine of Muse Spark's row-sharded prefill.

Needs a gfx950 GPU with FlyDSL: the masked combine is compared bit for bit with the combine
on the zero-filled slot rows it replaces, and the packed row layout with the quantizer the
experts run on the same rows.
"""

import pytest
import torch

pytest.importorskip("aiter")

from atom.models import muse_prefill_experts as experts
from atom.models.muse_fused_flydsl import combine_flydsl


def _gfx950() -> bool:
    if not torch.cuda.is_available():
        return False
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx() == "gfx950"


pytestmark = pytest.mark.skipif(not _gfx950(), reason="needs a gfx950 GPU")

DEV = "cuda"


@pytest.mark.parametrize("rows", [1, 7, 64, 513, 2048])
@pytest.mark.parametrize("lo", [0, 64, 128, 192])
def test_combine_masked_equals_the_zero_filled_combine(rows, lo):
    torch.manual_seed(rows + lo)
    w = (torch.randn(experts.HIDDEN, device=DEV) * 0.5 + 1).to(torch.bfloat16)
    y = (torch.randn(rows, 8, experts.HIDDEN, device=DEV) * 3).to(torch.bfloat16)
    scores = torch.rand(rows, 8, device=DEV, dtype=torch.float32)
    ids = torch.randint(0, 256, (rows, 8), device=DEV, dtype=torch.int32)
    local = (ids >= lo) & (ids < lo + experts.LOCAL_EXPERTS)
    zero_filled = y.clone()
    zero_filled[~local] = 0
    # The rows the masked kernel must not read are NaN: reading one would poison the sum.
    poisoned = y.clone()
    poisoned[~local] = float("nan")
    expected = combine_flydsl(zero_filled, scores, w, 1e-6)
    out = torch.full(
        (rows + 5, experts.HIDDEN), 7, dtype=torch.bfloat16, device=DEV
    )  # only the leading rows are written
    experts.combine_masked(poisoned, scores, ids, lo, w, 1e-6, out)
    torch.cuda.synchronize()
    assert torch.equal(out[:rows], expected)
    assert bool((out[rows:] == 7).all())


class _Norm:
    effective_weight = None
    eps = 1e-6


class _Mlp:
    pre_expert_norm = _Norm()


def test_pack_layout_matches_the_quantizer():
    from aiter import QuantType, dtypes
    from aiter.fused_moe import get_quant

    torch.manual_seed(0)
    rows = 96
    proj = (torch.randn(rows, experts.HIDDEN, device=DEV) * 2).to(torch.bfloat16)
    ids = torch.randint(0, 256, (rows, 8), device=DEV, dtype=torch.int32)
    scores = torch.rand(rows, 8, device=DEV, dtype=torch.float32)
    _Norm.effective_weight = (torch.randn(experts.HIDDEN, device=DEV) * 0.3 + 1).to(
        torch.bfloat16
    )

    packed = experts.pack(_Mlp(), proj, ids, scores)
    assert packed.shape == (rows, experts.ROW_BF16) and packed.dtype == torch.bfloat16
    assert experts.ROW_BYTES == 2240
    u8, i32 = packed.view(torch.uint8), packed.view(torch.int32)
    assert torch.equal(i32[:, experts._OFF_ID // 4 : experts._OFF_SCORE // 4], ids)
    assert torch.equal(
        i32[:, experts._OFF_SCORE // 4 :].contiguous().view(torch.float32), scores
    )

    h = torch.ops.muse_fused.pre_expert_norm_expand(
        proj, _Norm.effective_weight, _Norm.eps, 1
    )
    a1, sc = get_quant(QuantType.per_1x32)(h, quant_dtype=dtypes.fp4x2)
    assert torch.equal(u8[:, : experts._OFF_SC], a1.view(torch.uint8))
    assert torch.equal(u8[:, experts._OFF_SC : experts._OFF_ID], sc.view(torch.uint8))
    # one row per token: the k = 1 norm is every slot of the k = 8 expansion
    expanded = torch.ops.muse_fused.pre_expert_norm_expand(
        proj, _Norm.effective_weight, _Norm.eps, 8
    )
    assert torch.equal(expanded.view(rows, 8, experts.HIDDEN)[:, 3], h)

    # the unpack the experts do on the gathered rows: contiguous copies of the right fields
    a1_back = u8[:, : experts._OFF_SC].contiguous().view(dtypes.fp4x2)
    sc_back = (
        u8[:, experts._OFF_SC : experts._OFF_ID].contiguous().view(dtypes.fp8_e8m0)
    )
    assert a1_back.is_contiguous() and sc_back.is_contiguous()
    assert torch.equal(a1_back.view(torch.uint8), a1.view(torch.uint8))
