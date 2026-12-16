# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""``hi_weights``' routed-expert packs from the experts ATOM loaded equal the packs from the checkpoint, byte for
byte, without a GPU. A whole layer packed both ways is in tests/gpu/test_deepseek_v41_mono_hi_weights.py, which
also holds the synthetic checkpoint helpers both halves use.
"""

from types import SimpleNamespace

import pytest
import torch
from gpu.test_deepseek_v41_mono_hi_weights import (
    RANK,
    _codes,
    _experts,
    hi_order_scales,
)


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_expert_packs_are_the_checkpoints(tp):
    """``expert_packs`` of ATOM's shuffled experts == ``pack_experts(.., "intra")`` of the checkpoint's (a small
    shape: 384-wide experts, a rank's 96-wide (TP4) or 192-wide (TP2) slice padded to the 128 step; down's 4 or 6
    scale groups padded to 8 by aiter; at TP8 the model's 2304-wide experts, a 288-wide slice padded to 384, down's 9
    scale groups padded to 16).
    """
    from atom.models.deepseek_v41.mono import hi_weights
    from atom.models.deepseek_v41.mono.hi.blocks.gfx950.moe_experts import pack_experts

    g = torch.Generator().manual_seed(7)
    n, inter, hidden = 3, 2304 if tp == 8 else 384, 256
    full = {}
    for e in range(n):
        for name, shape in (
            ("w1", (inter, hidden)),
            ("w3", (inter, hidden)),
            ("w2", (hidden, inter)),
        ):
            full[f"ffn.experts.{e}.{name}.weight"] = torch.randint(0, 256, (shape[0], shape[1] // 2), dtype=torch.uint8,
                                                                   generator=g)  # fmt: skip
            full[f"ffn.experts.{e}.{name}.scale"] = _codes(
                shape[0], shape[1] // 32, g=g
            )
    experts = _experts(full, n, inter, hidden, g, tp)
    ours = hi_weights.expert_packs(experts, inter, tp)
    ref = [SimpleNamespace(**{k: SimpleNamespace(packed=full[f"ffn.experts.{e}.{k}.weight"],
                                                 codes=full[f"ffn.experts.{e}.{k}.scale"]) for k in ("w1", "w2", "w3")})
           for e in range(n)]  # fmt: skip
    theirs = pack_experts(ref, "moe", tp, RANK, "intra")
    assert set(ours) == set(theirs)
    for k in ("moe.ug.w", "moe.down.w"):  # the weights: ATOM's bytes are the packs'
        assert torch.equal(ours[k].view(torch.uint8), theirs[k].view(torch.uint8)), k
    for k, v in hi_order_scales(
        experts, inter, tp
    ).items():  # the codes, reordered: the packs'
        assert torch.equal(v, theirs[k]), k
    # the kernels' index over ATOM's codes in place (``moe_experts._gemv(cols=)``: the staged task's 32-row blocks,
    # byte (rg // 2) cols 32 + (st // 2) 256 + lane 4 + (st % 2) 2 + rg % 2) == the pack's byte (rg steps + st) 64 +
    # lane, for every expert, row group, K step and lane of the live rows and K groups
    live = inter // tp
    pad = -(-live // 128) * 128
    for key, n_rows, kk, live_rows, live_k in (("moe.ug", 2 * pad, hidden, live, hidden), ("moe.down", hidden, pad,
                                                                                         hidden, live)):  # fmt: skip
        steps, cols = kk // 128, -(-kk // 32 // 8) * 8
        e, rg, st, lane = torch.meshgrid(torch.arange(n), torch.arange(n_rows // 16), torch.arange(steps),
                                         torch.arange(64), indexing="ij")  # fmt: skip
        at = (
            e * (n_rows * cols)
            + (rg // 2) * (cols * 32)
            + (st // 2) * 256
            + lane * 4
            + (st % 2) * 2
            + rg % 2
        )
        want = e * (n_rows * kk // 32) + (rg * steps + st) * 64 + lane
        row = (
            (rg % 2) * pad + (rg // 2) * 16 + lane % 16
            if key == "moe.ug"
            else rg * 16 + lane % 16
        )
        ok = ((row % pad if key == "moe.ug" else row) < live_rows) & (
            4 * st + lane // 16 < live_k // 32
        )
        assert torch.equal(
            ours[key + ".ws"][at[ok]], theirs[key + ".ws"][want[ok]]
        ), key
    # a padding code 255 (E8M0 NaN) is refused, before anything is packed (``check_experts``, the install's check):
    # the kernels apply the padding's codes to its zero weights
    hi_weights.check_experts(experts, inter, tp)
    experts.w13_weight_scale.view(torch.uint8).reshape(-1)[
        -1
    ] = 255  # (the last byte: the up half's last row: padding)
    with pytest.raises(hi_weights.MonoUnsupported, match="255"):
        hi_weights.check_experts(experts, inter, tp)
