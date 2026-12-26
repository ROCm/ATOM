# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for DeepSeek-V4.1 persistent shared-expert packing and dispatch."""

import sys
import types
from unittest import mock

import pytest
import torch

from atom.models.deepseek_v41 import persistent_shared as ps


class _FakeSharedExperts:
    """Minimal stand-in for AITER's SharedExperts base class."""

    def __init__(self, x, x_scale, w1, w1_scale, w2, w2_scale):
        self.x = x
        self.x_scale = x_scale
        self.w1 = w1
        self.w1_scale = w1_scale
        self.w2 = w2
        self.w2_scale = w2_scale
        self.output = torch.zeros(x.shape[0], w2.shape[1], dtype=torch.bfloat16)

    def spec(self, stage, occupancy, *, workers=0):
        return (self.x.shape[0], self.w1.shape[1], self.x.shape[1], 128, 256, 256, 3, 1)


def _make_fake_expert(
    num_rows=64, hidden_size=64, *, group_rows=32, dtype=torch.float8_e4m3fn
):
    gate_w = (
        torch.arange(2 * num_rows * hidden_size, dtype=torch.int32)
        .reshape(2 * num_rows, hidden_size)
        .to(dtype)
    )
    gate_s = torch.arange(
        (2 * num_rows // 32) * (hidden_size // 32), dtype=torch.uint8
    ).reshape(2 * num_rows // 32, hidden_size // 32)
    down_w = torch.zeros(hidden_size, num_rows, dtype=dtype)
    down_s = torch.zeros(hidden_size // 32, num_rows // 32, dtype=torch.uint8)
    gate = types.SimpleNamespace(
        native_a8_group_rows=group_rows, weight=gate_w, weight_scale=gate_s
    )
    down = types.SimpleNamespace(
        native_a8_group_rows=group_rows, weight=down_w, weight_scale=down_s
    )
    return types.SimpleNamespace(gate_up_proj=gate, w2=down)


def test_pack_gate_rows_interleaves_complete_32_row_groups():
    # Two halves (gate, up), each with 2 blocks of 32 rows (total 128 rows).
    gate = torch.zeros((64, 4), dtype=torch.uint8)
    gate[:32] = 1
    gate[32:] = 2
    up = torch.zeros((64, 4), dtype=torch.uint8)
    up[:32] = 11
    up[32:] = 12
    combined = torch.cat([gate, up], dim=0)

    packed = ps.pack_gate_rows(combined, 32)
    assert packed.shape == (1, 128, 4)
    assert torch.all(packed[0, 0:32] == 1)
    assert torch.all(packed[0, 32:64] == 11)
    assert torch.all(packed[0, 64:96] == 2)
    assert torch.all(packed[0, 96:128] == 12)


def test_prepare_weights_packs_gate_and_down():
    expert = _make_fake_expert(num_rows=64, hidden_size=64)
    w1, w1_s, w2, w2_s = ps.prepare_weights(expert)
    assert w1.shape == (1, 128, 64)
    assert w1_s.shape == (1, 4, 2)
    assert w1_s.dtype == torch.uint8
    assert w2.shape == (1, 64, 64)
    assert w2_s.shape == (1, 2, 2)
    # Gate scale rows [0, 1] and up scale rows [2, 3] interleave to [0, 2, 1, 3].
    assert torch.equal(w1_s[0, 0], expert.gate_up_proj.weight_scale[0])
    assert torch.equal(w1_s[0, 1], expert.gate_up_proj.weight_scale[2])
    assert torch.equal(w1_s[0, 2], expert.gate_up_proj.weight_scale[1])
    assert torch.equal(w1_s[0, 3], expert.gate_up_proj.weight_scale[3])


def test_prepare_weights_rejects_non_group32():
    bad = _make_fake_expert(group_rows=128)
    with pytest.raises(ValueError, match="MXFP8 group32"):
        ps.prepare_weights(bad)


def test_persistent_shared_spec_and_fallback():
    ps._persistent_shared_cls.cache_clear()
    try:
        with mock.patch.object(
            ps, "_load_aiter_shared_experts", return_value=_FakeSharedExperts
        ):
            expert = _make_fake_expert(num_rows=64, hidden_size=64)
            weights = ps.prepare_weights(expert)
            x_fp8 = torch.zeros((16, 64), dtype=torch.float8_e4m3fn)
            x_scale = torch.zeros((16, 2), dtype=torch.uint8)
            expected = torch.full((16, 64), 3.0, dtype=torch.bfloat16)

            handle = ps.build_persistent_shared(
                x_fp8, x_scale, weights, fallback=lambda: expected
            )
            assert handle.spec(1, 2)[-1] == 32
            assert len(handle.spec(1, 2)) == 9
            assert len(handle.spec(2, 2)) == 8

            out = handle.forward()
            assert torch.equal(out, expected)
            assert torch.equal(handle.output, expected)

            no_fb = ps.build_persistent_shared(x_fp8, x_scale, weights)
            with pytest.raises(RuntimeError, match="requires S1F"):
                no_fb.forward()
    finally:
        ps._persistent_shared_cls.cache_clear()


def test_mega_supports_shared_experts_detection():
    class _WithShared:
        def forward(self, x, shared_experts=None):
            return x

    class _WithoutShared:
        def forward(self, x, shared_add=None):
            return x

    assert ps.mega_supports_shared_experts(_WithShared()) is True
    assert ps.mega_supports_shared_experts(_WithoutShared()) is False
    assert ps.mega_supports_shared_experts(None) is False


def test_mori_v2_forwards_persistent_shared_to_mega():
    from aiter_stub import stubbed_aiter

    with stubbed_aiter(
        "aiter.fused_moe",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.moe_common",
        "aiter.ops.flydsl.shared_expert",
    ):
        from atom.model_ops.fused_moe.mori_v2_prepare_finalize import (
            MoriV2ModularKernel,
        )

    fake_mod = types.ModuleType("aiter.ops.flydsl.shared_expert")
    fake_mod.SharedExperts = _FakeSharedExperts

    captured = {}

    class _FakeMega:
        max_tokens_per_rank = 16

        def __call__(self, *args, **kwargs):
            captured.update(kwargs)
            return torch.zeros((4, 64), dtype=torch.bfloat16)

    prep = types.SimpleNamespace(
        mega=_FakeMega(),
        num_dispatchers=lambda: 1,
        combine_wire_for_step=lambda: "bf16",
    )
    kernel = object.__new__(MoriV2ModularKernel)
    torch.nn.Module.__init__(kernel)
    kernel.prepare_finalize = prep

    expert = _make_fake_expert(num_rows=64, hidden_size=64)
    shared = _FakeSharedExperts(
        torch.zeros((4, 64), dtype=torch.float8_e4m3fn),
        torch.zeros((4, 2), dtype=torch.uint8),
        *ps.prepare_weights(expert),
    )

    with (
        mock.patch.dict(sys.modules, {"aiter.ops.flydsl.shared_expert": fake_mod}),
        mock.patch.object(kernel, "_assert_recipe_matches"),
        mock.patch.object(kernel, "_recv_bound", return_value=None),
    ):
        out = kernel.forward(
            hidden_states=torch.zeros((4, 64), dtype=torch.bfloat16),
            w1=torch.zeros((2, 64, 32), dtype=torch.uint8),
            w2=torch.zeros((2, 64, 32), dtype=torch.uint8),
            topk_weights=torch.ones((4, 2), dtype=torch.float32),
            topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            shared_add=shared,
        )

    assert out.shape == (4, 64)
    assert captured["shared_experts"] is shared
    assert captured["shared_add"] is None
