# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for DeepSeek-V4.1 persistent shared-expert packing and dispatch."""

import sys
import types
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter, importable, stubbed_aiter

from atom.models.deepseek_v41 import persistent_shared as ps

_FAKE_TRITON = () if importable("triton") else ("triton", "triton.language")


class _FakeSharedExperts:
    """Minimal stand-in for AITER's SharedExperts class (ROCm/aiter#10339)."""

    def __init__(self, x, x_scale, w1, w1_scale, w2, w2_scale):
        self.x = x
        self.x_scale = x_scale
        self.w1 = w1
        self.w1_scale = w1_scale
        self.w2 = w2
        self.w2_scale = w2_scale
        self.output = torch.zeros(1, x.shape[0], w2.shape[1], dtype=torch.bfloat16)

    def gate_up_spec(self, occupancy, routed_tile_m, workers, tokens):
        return (self.w1.shape[1], self.x.shape[1], 128, 256, 256, 3, 32, 1)


def _make_fake_expert(
    num_rows=64,
    hidden_size=64,
    *,
    group_rows=32,
    dtype=torch.float8_e4m3fn,
    swiglu_limit=10.0,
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
    return types.SimpleNamespace(gate_up_proj=gate, w2=down, swiglu_limit=swiglu_limit)


def _make_fake_moe_experts(
    *, supports_shared=True, use_triton_ep=False, swiglu_limit=10.0
):
    class _WithShared:
        def __init__(self, limit):
            self.swiglu_limit = limit

        def forward(self, x, shared_experts=None):
            return x

    class _WithoutShared:
        def __init__(self, limit):
            self.swiglu_limit = limit

        def forward(self, x, shared_add=None):
            return x

    mega = (
        _WithShared(swiglu_limit) if supports_shared else _WithoutShared(swiglu_limit)
    )
    prep = types.SimpleNamespace(mega=mega)
    fused = types.SimpleNamespace(prepare_finalize=prep)
    qm = types.SimpleNamespace(fused_experts=fused, use_triton_ep=use_triton_ep)
    return types.SimpleNamespace(quant_method=qm)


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


def test_load_aiter_shared_experts_activates_with_gate_up_spec():
    fake_mod = types.ModuleType("aiter.ops.flydsl.shared_expert")
    fake_mod.SharedExperts = _FakeSharedExperts
    ps._load_aiter_shared_experts.cache_clear()
    try:
        with (
            stubbed_aiter(
                "aiter.ops.flydsl",
            ),
            mock.patch.dict(sys.modules, {"aiter.ops.flydsl.shared_expert": fake_mod}),
        ):
            assert ps._load_aiter_shared_experts() is _FakeSharedExperts
    finally:
        ps._load_aiter_shared_experts.cache_clear()

    # Rejects an older SharedExperts lacking gate_up_spec.
    class _LegacyShared:
        pass

    legacy_mod = types.ModuleType("aiter.ops.flydsl.shared_expert")
    legacy_mod.SharedExperts = _LegacyShared
    ps._load_aiter_shared_experts.cache_clear()
    try:
        with (
            stubbed_aiter("aiter.ops.flydsl"),
            mock.patch.dict(
                sys.modules, {"aiter.ops.flydsl.shared_expert": legacy_mod}
            ),
        ):
            assert ps._load_aiter_shared_experts() is None
    finally:
        ps._load_aiter_shared_experts.cache_clear()


def test_build_persistent_shared_returns_aiter_handle_directly():
    with mock.patch.object(
        ps, "_load_aiter_shared_experts", return_value=_FakeSharedExperts
    ):
        expert = _make_fake_expert(num_rows=64, hidden_size=64)
        weights = ps.prepare_weights(expert)
        x_fp8 = torch.zeros((16, 64), dtype=torch.float8_e4m3fn)
        x_scale = torch.zeros((16, 2), dtype=torch.uint8)

        handle = ps.build_persistent_shared(x_fp8, x_scale, weights)
        assert type(handle) is _FakeSharedExperts
        assert handle.w1_scale.shape == (1, 4, 2)


def test_persistent_shared_supported_rejects_triton_ep_and_limit_mismatch():
    expert = _make_fake_expert(num_rows=64, hidden_size=64, swiglu_limit=10.0)
    flydsl_experts = _make_fake_moe_experts(
        supports_shared=True, use_triton_ep=False, swiglu_limit=10.0
    )
    triton_experts = _make_fake_moe_experts(
        supports_shared=True, use_triton_ep=True, swiglu_limit=10.0
    )
    mismatch_experts = _make_fake_moe_experts(
        supports_shared=True, use_triton_ep=False, swiglu_limit=0.0
    )
    with mock.patch.object(
        ps, "_load_aiter_shared_experts", return_value=_FakeSharedExperts
    ):
        assert ps.persistent_shared_supported(flydsl_experts, expert) is True
        assert ps.persistent_shared_supported(triton_experts, expert) is False
        assert ps.persistent_shared_supported(mismatch_experts, expert) is False
    # Older AITER without SharedExperts stays inert.
    with mock.patch.object(ps, "_load_aiter_shared_experts", return_value=None):
        assert ps.persistent_shared_supported(flydsl_experts, expert) is False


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
    with stubbed_aiter(
        "aiter.fused_moe",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.moe_common",
        "aiter.ops.flydsl.shared_expert",
        *_FAKE_TRITON,
    ):
        from atom.model_ops.fused_moe.mori_v2_prepare_finalize import (
            MoriV2ModularKernel,
        )

    fake_mod = types.ModuleType("aiter.ops.flydsl.shared_expert")
    fake_mod.SharedExperts = _FakeSharedExperts

    captured = {}

    class _FakeMega:
        max_tokens_per_rank = 16
        swiglu_limit = 10.0

        def forward(self, *args, shared_experts=None, **kwargs):
            captured["shared_experts"] = shared_experts
            captured.update(kwargs)
            return torch.zeros((4, 64), dtype=torch.bfloat16)

        def __call__(self, *args, **kwargs):
            return self.forward(*args, **kwargs)

    mega = _FakeMega()
    assert ps.mega_supports_shared_experts(mega) is True

    prep = types.SimpleNamespace(
        mega=mega,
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

    # Refuses persistent shared handle if triton_experts is also supplied.
    with (
        mock.patch.dict(sys.modules, {"aiter.ops.flydsl.shared_expert": fake_mod}),
        pytest.raises(RuntimeError, match="FlyDSL MegaMoE"),
    ):
        kernel.forward(
            hidden_states=torch.zeros((4, 64), dtype=torch.bfloat16),
            w1=torch.zeros((2, 64, 32), dtype=torch.uint8),
            w2=torch.zeros((2, 64, 32), dtype=torch.uint8),
            topk_weights=torch.ones((4, 2), dtype=torch.float32),
            topk_ids=torch.zeros((4, 2), dtype=torch.int32),
            shared_add=shared,
            moe_extra_args={"triton_experts": {"w13_weight": None}},
        )


def test_moe_use_persistent_shared_gates_and_single_stream_dispatch(caplog):
    import logging

    with atom_without_aiter() as load:
        v41_moe = load("atom.models.deepseek_v41.moe")
        ps_mod = load("atom.models.deepseek_v41.persistent_shared")

        MoE = v41_moe.MoE
        layer = object.__new__(MoE)
        torch.nn.Module.__init__(layer)
        layer.tp_size = 1
        layer._persistent_weights = None
        layer.shared_experts = _make_fake_expert(num_rows=64, hidden_size=64)
        seen = {}

        class _FakeExperts:
            def __init__(self, inner):
                self.quant_method = inner.quant_method

            def combine_accepts_shared(self, n):
                return n > 0

            def _routing_logits(self, x, logits):
                return logits

            def forward_impl(self, x, logits, shared_add=None):
                seen["shared_add"] = shared_add
                return torch.full_like(x, 2.0)

        layer.experts = _FakeExperts(_make_fake_moe_experts(supports_shared=True))
        layer.router_logits = lambda x: torch.zeros((x.shape[0], 4))

        with mock.patch.object(
            ps_mod, "_load_aiter_shared_experts", return_value=_FakeSharedExperts
        ):
            assert layer._use_persistent_shared(0) is False
            assert layer._use_persistent_shared(4) is True

            # torch.compiler.is_compiling() disables fusion and logs once.
            MoE._persistent_shared_compile_logged = False
            with (
                caplog.at_level(logging.INFO, logger="atom"),
                mock.patch.object(torch.compiler, "is_compiling", return_value=True),
            ):
                assert layer._use_persistent_shared(4) is False
                assert layer._use_persistent_shared(4) is False
            compile_logs = [
                r.message
                for r in caplog.records
                if "torch.compile is tracing" in r.message
            ]
            assert len(compile_logs) == 1

            # single_stream_moe_forward packs weights lazily and passes SharedExperts.
            x = torch.zeros((4, 64), dtype=torch.bfloat16)
            x_fp8 = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
            x_scale = torch.zeros((4, 2), dtype=torch.uint8)
            with mock.patch.object(v41_moe, "v41_record_tbo_expert_output"):
                out = layer.single_stream_moe_forward(x, x_fp8=x_fp8, x_scale=x_scale)
            assert out.shape == (4, 64)
            assert type(seen["shared_add"]) is _FakeSharedExperts
            assert layer._persistent_weights is not None
