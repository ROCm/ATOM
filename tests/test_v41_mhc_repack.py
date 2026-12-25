# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""DeepSeek-V4.1's layers read their mHC weights packed at load
(`hc_*_fn_packed`); a weight sync that rewrites `hc_*_fn` re-packs them."""

import pytest
import torch
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def model():
    with atom_without_aiter() as load:
        yield load("atom.models.deepseek_v41.model")


def test_a_sync_repacks_the_mhc_weights_in_place(model, monkeypatch):
    monkeypatch.setattr(model, "pack_mhc_fn", lambda fn: fn * 2)
    block = object.__new__(model.Block)
    torch.nn.Module.__init__(block)
    for sublayer in ("attn", "ffn"):
        block.register_parameter(
            f"hc_{sublayer}_fn", torch.nn.Parameter(torch.ones(2, 3), False)
        )
        block.register_buffer(f"hc_{sublayer}_fn_packed", torch.zeros(2, 3))
    packed = block.hc_attn_fn_packed
    with torch.no_grad():
        block.hc_attn_fn.fill_(3.0)

    block.after_weight_update()

    assert block.hc_attn_fn_packed is packed, "captured graphs read this buffer"
    assert packed.eq(6.0).all() and block.hc_ffn_fn_packed.eq(2.0).all()


def test_no_pack_no_repack(model, monkeypatch):
    """The Triton mHC backend packs nothing (`pack_mhc_fn` gives None)."""
    monkeypatch.setattr(model, "pack_mhc_fn", lambda fn: None)
    block = object.__new__(model.Block)
    torch.nn.Module.__init__(block)
    for sublayer in ("attn", "ffn"):
        block.register_parameter(
            f"hc_{sublayer}_fn", torch.nn.Parameter(torch.ones(2, 3), False)
        )
        block.register_buffer(f"hc_{sublayer}_fn_packed", None)
    block.after_weight_update()
    assert block.hc_attn_fn_packed is None
