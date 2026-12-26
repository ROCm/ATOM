# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One BF16 wo_a row on MI308X: the inverse RoPE and the projection in one AITER
launch, against the separate Triton inverse RoPE and bmm."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.model_ops.deepseek_v41.rotary import RotaryEmbedding
from atom.models.deepseek_v41 import attention

HEADS, HEAD_DIM, GROUPS, RANK = 16, 512, 2, 1024
MAX_POS = 100_000

requires_kernel = pytest.mark.skipif(
    not attention._woa_rope_fusable(HEADS, HEAD_DIM, GROUPS, RANK),
    reason="needs AITER's inverse_rope_group_gemv on an 80-CU MI308X",
)


def _model(fusable, weight):
    return SimpleNamespace(
        heads=HEADS,
        head_dim=HEAD_DIM,
        groups=GROUPS,
        o_rank=RANK,
        _woa_rope_fusable=fusable,
        wo_a=SimpleNamespace(runs_bf16=True, weight=weight),
        wo_b=Mock(side_effect=lambda y: y),
    )


def _case(seed, rows=1):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    weight = torch.randn(
        GROUPS * RANK, HEADS * HEAD_DIM // GROUPS, device="cuda", generator=generator
    )
    output = torch.randn(
        1, rows, HEADS, HEAD_DIM, device="cuda", generator=generator
    ).bfloat16()
    return (weight * 0.02).bfloat16(), output


@pytest.fixture(scope="module")
def ropes():
    window = RotaryEmbedding(64, MAX_POS, base=10000).cuda()
    compressed = RotaryEmbedding(
        64,
        MAX_POS,
        base=160000,
        original_length=65536,
        factor=16,
        beta_fast=32,
        beta_slow=1,
    ).cuda()
    return window, compressed


@requires_kernel
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("pos_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("position", [0, 1, 8191, 65535, 65536, MAX_POS - 1])
def test_one_row_matches_the_separate_steps(ropes, compressed, pos_dtype, position):
    rope = ropes[compressed]
    weight, output = _case(position)
    positions = torch.tensor([[position]], device="cuda", dtype=pos_dtype)
    original = output.clone()
    fused = attention.Attention._project_out(
        _model(True, weight), output, rope, positions
    )
    assert torch.equal(output.view(torch.int16), original.view(torch.int16))
    rotated = rope(original.clone(), positions.flatten(), inverse=True)
    native = attention.Attention._project_out(
        _model(False, weight), original.clone(), rope, positions
    )
    # The kernel on the Triton-rotated row with identity tables: same bits.
    identity = attention.inverse_rope_group_gemv(
        rotated.view(1, HEADS, HEAD_DIM),
        torch.zeros(1, dtype=pos_dtype, device="cuda"),
        torch.ones(1, 32, dtype=torch.bfloat16, device="cuda"),
        torch.zeros(1, 32, dtype=torch.bfloat16, device="cuda"),
        weight.view(GROUPS, RANK, -1),
    )
    assert torch.equal(
        fused.view(torch.int16), identity.view(1, 1, -1).view(torch.int16)
    )
    expected = torch.einsum(
        "gk,grk->gr",
        rotated.view(GROUPS, -1).double(),
        weight.view(GROUPS, RANK, -1).double(),
    ).flatten()
    fused_error = (fused.flatten().double() - expected).abs().max()
    native_error = (native.flatten().double() - expected).abs().max()
    assert fused.shape == native.shape == (1, 1, GROUPS * RANK)
    assert fused_error <= 2 * native_error, (fused_error, native_error)
    assert (fused.flatten().double() - expected).norm() / expected.norm() < 4e-3


@requires_kernel
def test_other_rows_and_inputs_keep_the_separate_steps(ropes):
    rope = ropes[0]

    class Fp32Tables:
        """Tables AITER refuses; the separate steps still use the real ones."""

        cos_cache = rope.cos_cache.float()
        sin_cache = rope.sin_cache.float()

        def __call__(self, *args, **kwargs):
            return rope(*args, **kwargs)

    for rows, tables in ((2, rope), (1, Fp32Tables())):
        weight, output = _case(7 + rows, rows=rows)
        positions = torch.arange(40, 40 + rows, device="cuda").view(1, rows)
        fused = attention.Attention._project_out(
            _model(True, weight), output.clone(), tables, positions
        )
        native = attention.Attention._project_out(
            _model(False, weight), output.clone(), rope, positions
        )
        assert torch.equal(fused.view(torch.int16), native.view(torch.int16)), rows
    for heads, head_dim, groups, rank in (
        (8, HEAD_DIM, GROUPS, RANK),
        (HEADS, 256, GROUPS, RANK),
        (HEADS, HEAD_DIM, 4, RANK),
        (HEADS, HEAD_DIM, GROUPS, 512),
    ):
        assert not attention._woa_rope_fusable(heads, head_dim, groups, rank)


def test_without_the_aiter_op(monkeypatch):
    monkeypatch.setattr(attention, "inverse_rope_group_gemv", None)
    assert not attention._woa_rope_fusable(HEADS, HEAD_DIM, GROUPS, RANK)


@pytest.mark.parametrize(
    "arch, cus, fusable",
    [
        ("gfx942:sramecc+:xnack-", 80, True),
        ("gfx942:sramecc+:xnack-", 304, False),
        ("gfx950:sramecc+:xnack-", 80, False),
    ],
)
def test_only_the_80_cu_gfx942_fuses(monkeypatch, arch, cus, fusable):
    monkeypatch.setattr(attention, "inverse_rope_group_gemv", Mock())
    monkeypatch.setattr(
        attention, "INVERSE_ROPE_GROUP_GEMV_SHAPE", (HEADS, HEAD_DIM, 64, GROUPS, RANK)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    props = SimpleNamespace(gcnArchName=arch, multi_processor_count=cus)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    assert attention._woa_rope_fusable(HEADS, HEAD_DIM, GROUPS, RANK) is fusable
