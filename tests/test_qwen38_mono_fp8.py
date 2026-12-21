# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen3.8-Flash-Next mono on the block-FP8 checkpoint: which quantization it recognizes as that family, the expert
weight helpers (block quantization, the shared expert's extra slot) and the bind-time layout checks of ATOM's
block-FP8 expert tensors. The deployment checks common to both families are tests/test_qwen38_mono.py.
"""

import fnmatch
from enum import Enum
from types import SimpleNamespace

import pytest
import torch

from atom.models.qwen38.mono import config as mono_config
from atom.models.qwen38.mono import families
from atom.models.qwen38.mono.kernels.weights.source import (
    LayoutError,
    WeightSpec,
    check,
)
from atom.models.qwen38.mono.weights import (
    _with_slot,
    block_fp8_experts,
    dequant_block_fp8,
    gdn_ba,
    quant_block_fp8,
)

# ATOM's Native FP8 deployment of the checkpoint (``--online_quant_config``)
_EXCLUDE = [
    "lm_head",
    "*mlp.gate",
    "*shared_expert_gate",
    "*mlp.experts*",
    "*mlp.shared_expert*",
    "*hyper_connection*",
    "*indexer*",
    "*.ple.*",
    "model.visual.*",
    "mtp.*",
]


class QuantType(Enum):
    """The members of aiter's ``QuantType`` the check reads (it compares their names: no aiter on the CPU lane)."""

    No = 0
    per_Token = 2
    per_1x128 = 3


def _fp8_quant(exclude=_EXCLUDE, online=True, block=(128, 128)):
    """The quant config ATOM builds for the checkpoint: experts per_1x128 as stored, online PTPC FP8 on every layer
    ``exclude`` does not name (``check_children``: a module's own name or any child's).
    """

    def get(name, use_online_quant=False, check_children=False):
        if not use_online_quant:
            stored = "mlp.experts" in name
            return SimpleNamespace(
                quant_type=QuantType.per_1x128 if stored else QuantType.No
            )
        names = [name, f"{name}.*"] if check_children else [name]
        if "mlp.experts" in name and "*mlp.experts*" in exclude:
            return SimpleNamespace(quant_type=QuantType.No)
        skipped = any(fnmatch.fnmatch(n, p) for n in names for p in exclude)
        return SimpleNamespace(
            quant_type=QuantType.No if skipped else QuantType.per_Token
        )

    hf = {"quant_method": "fp8", "activation_scheme": "dynamic"}
    if block is not None:
        hf["weight_block_size"] = list(block)
    return SimpleNamespace(
        quant_method="fp8",
        hf_quant_config=hf,
        online_quant=online,
        get_layer_quant_config=get,
    )


def test_the_block_fp8_checkpoint_under_atoms_online_ptpc_is_its_family():
    config = SimpleNamespace(quant_config=_fp8_quant())
    assert mono_config.checkpoint_family(config) == families.FP8BLOCK


@pytest.mark.parametrize(
    "quant",
    [
        _fp8_quant(online=False),  # attention left BF16: not what the programs read
        _fp8_quant(block=None),  # per-tensor / per-channel FP8 experts
        _fp8_quant(block=(64, 64)),
        # the experts or the shared expert quantized online: other bytes than the checkpoint's
        _fp8_quant(exclude=[p for p in _EXCLUDE if p != "*mlp.experts*"]),
        _fp8_quant(exclude=[p for p in _EXCLUDE if p != "*mlp.shared_expert*"]),
        _fp8_quant(exclude=[p for p in _EXCLUDE if p != "mtp.*"]),
        # one layer's projection kept BF16 by Native: prefill and verify would multiply by different weights
        _fp8_quant(exclude=_EXCLUDE + ["*layers.1.linear_attn.out_proj"]),
        _fp8_quant(exclude=_EXCLUDE + ["*layers.47.self_attn.o_proj"]),
        # ... named as Native's modules resolve it: the ``model.layers.N`` spelling, a fused module (an exclusion of
        # ``q_proj`` after ``remap_layer_name``), the packed GDN input projection
        _fp8_quant(exclude=_EXCLUDE + ["model.layers.1.linear_attn.out_proj"]),
        _fp8_quant(
            exclude=_EXCLUDE + ["model.language_model.layers.47.self_attn.qkv_proj"]
        ),
        _fp8_quant(exclude=_EXCLUDE + ["*in_proj_qkvzba"]),
    ],
)
def test_other_fp8_deployments_are_no_family(quant):
    assert mono_config.checkpoint_family(SimpleNamespace(quant_config=quant)) is None


def test_block_quantization_round_trips_within_e4m3():
    torch.manual_seed(0)
    # blocks of very different magnitude
    w = torch.randn(256, 384) * torch.logspace(-3, 1, 384)
    w[128:, 256:] = 0  # an all-zero block
    q, s = quant_block_fp8(w.to(torch.bfloat16))
    assert q.dtype == torch.float8_e4m3fn and s.shape == (2, 3)
    assert s[1, 2] == 1 and not q[128:, 256:].float().any()
    back = dequant_block_fp8(q, s).float()
    ref = w.to(torch.bfloat16).float()
    # E4M3 (3 mantissa bits): half an ulp, at most |w| / 16, or half the scaled subnormal step 2^-9; then the
    # BF16 rounding of the dequantized value
    for r in range(2):
        for c in range(3):
            blk = (slice(r * 128, r * 128 + 128), slice(c * 128, c * 128 + 128))
            err = (back[blk] - ref[blk]).abs()
            tol = ref[blk].abs() * (1 / 16 + 2.0**-8) + s[r, c] * 2.0**-10
            assert bool((err <= tol).all())
    with pytest.raises(ValueError, match="do not tile"):
        dequant_block_fp8(q, s[:, :2])


def test_the_extra_slot_keeps_the_parameter_a_view_with_its_attributes():
    param = torch.nn.Parameter(torch.arange(24.0).reshape(4, 2, 3), requires_grad=False)
    param.is_shuffled = True
    before = param.clone()
    full = _with_slot(param, torch.full((2, 3), -1.0))
    assert full.shape == (5, 2, 3) and full.is_shuffled is True
    assert torch.equal(param, before) and param.data_ptr() == full.data_ptr()
    assert torch.equal(full[4], torch.full((2, 3), -1.0))


def test_block_fp8_expert_layout_checks():
    w = torch.zeros(3, 256, 128, dtype=torch.float8_e4m3fn)
    s = torch.ones(3, 2, 1)
    wspec = WeightSpec(
        "w13",
        "aiter.fp8blk.moe",
        (3, 256, 128),
        (torch.float8_e4m3fn,),
        attrs=(("is_shuffled", True),),
    )
    sspec = WeightSpec("s13", "f32.blk.moe", (3, 2, 1), (torch.float32,))
    with pytest.raises(LayoutError, match="is_shuffled"):
        check(w, wspec)  # unshuffled bytes look the same; only the flag tells
    w.is_shuffled = True
    check(w, wspec)
    check(s, sspec)
    s[-1, 1, 0] = 0
    with pytest.raises(LayoutError, match="finite and positive"):
        check(s, sspec)


def test_gdn_b_a_kept_bf16_where_atom_keeps_them_and_dequantized_where_stored_fp8():
    w = torch.randn(32, 64).to(torch.bfloat16)
    # the block-FP8 checkpoint: ATOM leaves b / a at source precision under online PTPC
    assert gdn_ba(w, None, ptpc=False) is w
    q = (torch.randn(32, 64) * 8).to(torch.float8_e4m3fn)
    s = torch.rand(32) + 0.5
    for ptpc in (False, True):  # a stored FP8 b / a is dequantized either way
        out = gdn_ba(q, s, ptpc=ptpc)
        assert out.dtype == torch.bfloat16
        assert torch.equal(out, (q.float() * s[:, None]).to(torch.bfloat16))


def test_block_fp8_experts_are_recognized_by_their_block_scales():
    def experts(w13, w2, s13):
        return SimpleNamespace(w13_weight=w13, w2_weight=w2, w13_weight_scale=s13)

    fp8 = torch.zeros(4, 256, 128, dtype=torch.float8_e4m3fn)
    blocks = torch.ones(4, 2, 1)
    assert block_fp8_experts(experts(fp8, fp8, blocks))
    assert not block_fp8_experts(experts(fp8, fp8, None))
    assert not block_fp8_experts(experts(fp8, fp8, torch.ones(4, 256)))  # per-row
    assert not block_fp8_experts(experts(fp8, fp8, torch.ones(4, 4, 1)))  # other blocks
    bf16 = fp8.to(torch.bfloat16)
    assert not block_fp8_experts(experts(bf16, bf16, blocks))
