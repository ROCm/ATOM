# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU unit tests for DeepSeek-V4.1 persistent shared-expert packing and dispatch."""

import enum
import logging
import sys
import types
from unittest import mock

import pytest
import torch
from aiter_stub import atom_without_aiter, importable, stubbed_aiter

from atom.models.deepseek_v41 import persistent_shared as ps

_FAKE_TRITON = () if importable("triton") else ("triton", "triton.language")


class _DispatchKind(str, enum.Enum):
    COMPACT = "compact"
    MORI = "mori"


class _CombineKind(str, enum.Enum):
    FUSED_SCATTER = "fused_scatter"
    MORI = "mori"


def _make_recipe(
    *,
    dispatch=_DispatchKind.COMPACT,
    combine=_CombineKind.FUSED_SCATTER,
    swiglu_limit=10.0,
):
    return types.SimpleNamespace(
        dispatch=dispatch,
        combine=combine,
        compute=types.SimpleNamespace(swiglu_limit=swiglu_limit),
    )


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
    *,
    supports_shared=True,
    use_triton_ep=False,
    swiglu_limit=10.0,
    dispatch=_DispatchKind.COMPACT,
    combine=_CombineKind.FUSED_SCATTER,
):
    recipe = _make_recipe(dispatch=dispatch, combine=combine, swiglu_limit=swiglu_limit)

    class _WithShared:
        def __init__(self, r):
            self.recipe = r

        def forward(self, x, shared_experts=None):
            return x

    class _WithoutShared:
        def __init__(self, r):
            self.recipe = r

        def forward(self, x, shared_add=None):
            return x

    mega = _WithShared(recipe) if supports_shared else _WithoutShared(recipe)
    prep = types.SimpleNamespace(mega=mega)
    fused = types.SimpleNamespace(prepare_finalize=prep)
    qm = types.SimpleNamespace(fused_experts=fused, use_triton_ep=use_triton_ep)
    return types.SimpleNamespace(quant_method=qm)


def test_pack_gate_rows_interleaves_complete_32_row_groups():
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
    assert torch.equal(w1_s[0, 0], expert.gate_up_proj.weight_scale[0])
    assert torch.equal(w1_s[0, 1], expert.gate_up_proj.weight_scale[2])
    assert torch.equal(w1_s[0, 2], expert.gate_up_proj.weight_scale[1])
    assert torch.equal(w1_s[0, 3], expert.gate_up_proj.weight_scale[3])


def test_prepare_weights_rejects_non_group32_and_non_fp8():
    with pytest.raises(ValueError, match="MXFP8 group32"):
        ps.prepare_weights(_make_fake_expert(group_rows=128))
    with pytest.raises(ValueError, match="MXFP8 group32"):
        ps.prepare_weights(_make_fake_expert(dtype=torch.bfloat16))


def test_load_aiter_shared_experts_activates_with_gate_up_spec():
    fake_mod = types.ModuleType("aiter.ops.flydsl.shared_expert")
    fake_mod.SharedExperts = _FakeSharedExperts
    ps._load_aiter_shared_experts.cache_clear()
    try:
        with (
            stubbed_aiter("aiter.ops.flydsl"),
            mock.patch.dict(sys.modules, {"aiter.ops.flydsl.shared_expert": fake_mod}),
        ):
            assert ps._load_aiter_shared_experts() is _FakeSharedExperts
    finally:
        ps._load_aiter_shared_experts.cache_clear()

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


def test_build_persistent_shared_reuses_handle_in_place():
    with mock.patch.object(
        ps, "_load_aiter_shared_experts", return_value=_FakeSharedExperts
    ):
        expert = _make_fake_expert(num_rows=64, hidden_size=64)
        weights = ps.prepare_weights(expert)
        x1 = torch.zeros((16, 64), dtype=torch.float8_e4m3fn)
        s1 = torch.full((16, 2), 3, dtype=torch.uint8)
        h1 = ps.build_persistent_shared(x1, s1, weights)
        assert type(h1) is _FakeSharedExperts
        assert h1.w1_scale.shape == (1, 4, 2)

        # Same shape reuses the existing handle and updates x / x_scale in place.
        x2 = torch.ones((16, 64), dtype=torch.float8_e4m3fn)
        s2 = torch.full((16, 2), 7, dtype=torch.uint8)
        h2 = ps.build_persistent_shared(x2, s2, weights, cached_handle=h1)
        assert h2 is h1
        assert torch.equal(h2.x, x2)
        assert torch.equal(h2.x_scale, s2)

        # Different token count allocates a new handle matching the new shape.
        x3 = torch.ones((8, 64), dtype=torch.float8_e4m3fn)
        s3 = torch.full((8, 2), 9, dtype=torch.uint8)
        h3 = ps.build_persistent_shared(x3, s3, weights, cached_handle=h2)
        assert h3 is not h1
        assert h3.x.shape == (8, 64)


def test_persistent_shared_supported_gates_recipe_triton_and_swiglu_limit():
    expert = _make_fake_expert(num_rows=64, hidden_size=64, swiglu_limit=10.0)
    ok = _make_fake_moe_experts(
        supports_shared=True, use_triton_ep=False, swiglu_limit=10.0
    )
    triton_ep = _make_fake_moe_experts(
        supports_shared=True, use_triton_ep=True, swiglu_limit=10.0
    )
    limit_mismatch = _make_fake_moe_experts(
        supports_shared=True, use_triton_ep=False, swiglu_limit=0.0
    )
    mori_dispatch = _make_fake_moe_experts(
        supports_shared=True, dispatch=_DispatchKind.MORI, swiglu_limit=10.0
    )
    mori_combine = _make_fake_moe_experts(
        supports_shared=True, combine=_CombineKind.MORI, swiglu_limit=10.0
    )
    with mock.patch.object(
        ps, "_load_aiter_shared_experts", return_value=_FakeSharedExperts
    ):
        assert ps.persistent_shared_supported(ok, expert) is True
        assert ps.persistent_shared_supported(triton_ep, expert) is False
        assert ps.persistent_shared_supported(limit_mismatch, expert) is False
        assert ps.persistent_shared_supported(mori_dispatch, expert) is False
        assert ps.persistent_shared_supported(mori_combine, expert) is False
    with mock.patch.object(ps, "_load_aiter_shared_experts", return_value=None):
        assert ps.persistent_shared_supported(ok, expert) is False


def test_mega_supports_shared_experts_detection():
    class _WithShared:
        recipe = _make_recipe()

        def forward(self, x, shared_experts=None):
            return x

    class _WithoutShared:
        recipe = _make_recipe()

        def forward(self, x, shared_add=None):
            return x

    class _WrongRecipe:
        recipe = _make_recipe(dispatch=_DispatchKind.MORI)

        def forward(self, x, shared_experts=None):
            return x

    assert ps.mega_supports_shared_experts(_WithShared()) is True
    assert ps.mega_supports_shared_experts(_WithoutShared()) is False
    assert ps.mega_supports_shared_experts(_WrongRecipe()) is False
    assert ps.mega_supports_shared_experts(None) is False


def test_mori_v2_forwards_persistent_shared_to_mega(caplog):
    with stubbed_aiter(
        "aiter.fused_moe",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.moe_common",
        "aiter.ops.flydsl.shared_expert",
        *_FAKE_TRITON,
    ):
        from atom.model_ops.fused_moe import mori_v2_prepare_finalize as mv2
        from atom.model_ops.fused_moe.mori_v2_prepare_finalize import (
            MoriV2ModularKernel,
        )

    mv2._shared_experts_cls.cache_clear()

    fake_mod = types.ModuleType("aiter.ops.flydsl.shared_expert")
    fake_mod.SharedExperts = _FakeSharedExperts

    captured = {}

    class _FakeMega:
        max_tokens_per_rank = 16
        recipe = _make_recipe(swiglu_limit=10.0)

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
        caplog.at_level(logging.INFO, logger="atom"),
        mock.patch.dict(sys.modules, {"aiter.ops.flydsl.shared_expert": fake_mod}),
        mock.patch.object(kernel, "_assert_recipe_matches"),
        mock.patch.object(kernel, "_recv_bound", return_value=None),
    ):
        for _ in range(2):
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
    active_logs = [
        r.message
        for r in caplog.records
        if "Persistent shared expert active" in r.message
    ]
    assert len(active_logs) == 1

    # Refuses non-SharedExperts object and triton_experts combination.
    try:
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
                shared_add=object(),
            )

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
    finally:
        mv2._shared_experts_cls.cache_clear()


def test_moe_persistent_shared_dispatch_caching_and_weight_reload(caplog):
    with atom_without_aiter() as load:
        v41_moe = load("atom.models.deepseek_v41.moe")
        ps_mod = load("atom.models.deepseek_v41.persistent_shared")

        MoE = v41_moe.MoE
        assert MoE.post_load_in_place is True
        layer = object.__new__(MoE)
        torch.nn.Module.__init__(layer)
        layer.tp_size = 1
        layer._persistent_weights = None
        layer._persistent_captured_handles = {}
        layer._persistent_eager_handle = None
        layer._persistent_capable = None
        layer.shared_experts = _make_fake_expert(num_rows=64, hidden_size=64)
        seen = []

        class _FakeExperts:
            def __init__(self, inner):
                self.quant_method = inner.quant_method
                self.accept = True

            def combine_accepts_shared(self, n):
                return self.accept and n > 0

            def _routing_logits(self, x, logits):
                return logits

            def forward_impl(self, x, logits, shared_add=None):
                seen.append(shared_add)
                return torch.full_like(x, 2.0)

        layer.experts = _FakeExperts(_make_fake_moe_experts(supports_shared=True))
        layer.router_logits = lambda x: torch.zeros((x.shape[0], 4))

        with mock.patch.object(
            ps_mod, "_load_aiter_shared_experts", return_value=_FakeSharedExperts
        ):
            assert layer._use_persistent_shared(0) is False
            layer.tp_size = 2
            assert layer._use_persistent_shared(4) is False
            layer.tp_size = 1
            layer.experts.accept = False
            assert layer._use_persistent_shared(4) is False
            layer.experts.accept = True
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
                if "torch.compile tracing" in r.message
            ]
            assert len(compile_logs) == 1

            # MoE.forward with hidden_fp8=None delegates to V4MoE.forward, and
            # dual_stream_moe_forward intercepts persistent shared (including under --level 3).
            x = torch.zeros((2, 2, 64), dtype=torch.bfloat16)
            q_fp8 = torch.ones((4, 64), dtype=torch.float8_e4m3fn)
            q_scale = torch.full((4, 2), 5, dtype=torch.uint8)
            # Pre-pack post_load clears any eager handle cleanly.
            layer._persistent_eager_handle = object()
            layer.post_load()
            assert layer._persistent_eager_handle is None

            with (
                torch.inference_mode(),
                mock.patch.object(v41_moe, "v41_record_tbo_expert_output"),
                mock.patch.object(
                    v41_moe, "quantize_fp8", return_value=(q_fp8, q_scale)
                ),
            ):
                out1 = layer.dual_stream_moe_forward(x.reshape(-1, 64))
                out2 = layer.dual_stream_moe_forward(x.reshape(-1, 64))
            assert out1.shape == (4, 64)
            assert out2.shape == (4, 64)
            assert len(seen) == 2
            assert seen[0] is seen[1]
            old_w1 = layer._persistent_weights[0]
            assert old_w1.is_inference()
            old_w1_ptr = old_w1.data_ptr()
            old_w1_s_ptr = layer._persistent_weights[1].data_ptr()

            # Mutate source weights (and rebind w2/w2_scale storage) and verify
            # post_load refreshes inference tensors in place even outside inference_mode.
            with torch.inference_mode():
                layer.shared_experts.gate_up_proj.weight.fill_(1.0)
                layer.shared_experts.gate_up_proj.weight_scale.fill_(42)
                layer.shared_experts.w2.weight = torch.full_like(
                    layer.shared_experts.w2.weight, 2.0
                )
                layer.shared_experts.w2.weight_scale = torch.full_like(
                    layer.shared_experts.w2.weight_scale, 99
                )
            layer.post_load()
            assert layer._persistent_weights is not None
            assert layer._persistent_weights[0].data_ptr() == old_w1_ptr
            assert layer._persistent_weights[1].data_ptr() == old_w1_s_ptr
            assert torch.all(layer._persistent_weights[1] == 42)
            assert torch.all(layer._persistent_weights[3] == 99)
            assert layer._persistent_capable is None

            # Captured CUDA-graph handles are kept alive per shape and reused on repeat calls.
            x4 = torch.zeros((4, 64), dtype=torch.bfloat16)
            x8 = torch.zeros((8, 64), dtype=torch.bfloat16)
            s4 = torch.zeros((4, 2), dtype=torch.uint8)
            s8 = torch.zeros((8, 2), dtype=torch.uint8)
            f4 = torch.zeros((4, 64), dtype=torch.float8_e4m3fn)
            f8 = torch.zeros((8, 64), dtype=torch.float8_e4m3fn)
            with (
                mock.patch.object(v41_moe, "v41_record_tbo_expert_output"),
                mock.patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ),
                mock.patch.object(
                    torch.Tensor,
                    "is_cuda",
                    new_callable=mock.PropertyMock,
                    return_value=True,
                ),
            ):
                layer.single_stream_moe_forward(x4, x_fp8=f4, x_scale=s4)
                layer.single_stream_moe_forward(x8, x_fp8=f8, x_scale=s8)
            assert set(layer._persistent_captured_handles.keys()) == {4, 8}
            cap4 = layer._persistent_captured_handles[4]
            cap8 = layer._persistent_captured_handles[8]
            # Repeat call on captured shape 4 reuses cap4 in place.
            f4_new = torch.ones((4, 64), dtype=torch.float8_e4m3fn)
            s4_new = torch.full((4, 2), 11, dtype=torch.uint8)
            with mock.patch.object(v41_moe, "v41_record_tbo_expert_output"):
                layer.single_stream_moe_forward(x4, x_fp8=f4_new, x_scale=s4_new)
            assert seen[-1] is cap4
            assert torch.equal(cap4.x, f4_new)
            assert torch.equal(cap4.x_scale, s4_new)

            # Eager call with another shape does not evict captured handles.
            x2 = torch.zeros((2, 64), dtype=torch.bfloat16)
            f2 = torch.zeros((2, 64), dtype=torch.float8_e4m3fn)
            s2 = torch.zeros((2, 2), dtype=torch.uint8)
            with mock.patch.object(v41_moe, "v41_record_tbo_expert_output"):
                layer.single_stream_moe_forward(x2, x_fp8=f2, x_scale=s2)
            assert layer._persistent_captured_handles[4] is cap4
            assert layer._persistent_captured_handles[8] is cap8
            layer.after_weight_update()
            assert layer._persistent_weights[0].data_ptr() == old_w1_ptr
            assert layer._persistent_captured_handles[4] is cap4

        # False fallback branches reach V4MoE.forward / single_stream / dual_stream,
        # and bare MoE.__new__(MoE) (as in test_image_routing.py) works without AttributeError.
        bare = MoE.__new__(MoE)
        torch.nn.Module.__init__(bare)
        fallback_calls = []
        with (
            mock.patch.object(
                v41_moe.V4MoE,
                "forward",
                lambda self, t: (fallback_calls.append("forward"), t)[1],
            ),
            mock.patch.object(
                v41_moe.V4MoE,
                "single_stream_moe_forward",
                lambda self, t, x_fp8=None, x_scale=None: (
                    fallback_calls.append("single"),
                    t,
                )[1],
            ),
            mock.patch.object(
                v41_moe.V4MoE,
                "dual_stream_moe_forward",
                lambda self, t: (fallback_calls.append("dual"), t)[1],
            ),
            mock.patch.object(ps_mod, "_load_aiter_shared_experts", return_value=None),
        ):
            out_bare = bare.forward(torch.zeros((1, 4, 64), dtype=torch.bfloat16))
            assert out_bare.shape == (1, 4, 64)
            layer._persistent_capable = None
            layer.single_stream_moe_forward(x4)
            layer.dual_stream_moe_forward(x4)
        assert fallback_calls == ["forward", "single", "dual"]


def test_import_error_paths_return_none():
    ps._load_aiter_shared_experts.cache_clear()
    try:
        with mock.patch.dict(sys.modules, {"aiter.ops.flydsl.shared_expert": None}):
            assert ps._load_aiter_shared_experts() is None
    finally:
        ps._load_aiter_shared_experts.cache_clear()

    with stubbed_aiter(
        "aiter.fused_moe",
        "aiter.ops.flydsl",
        "aiter.ops.flydsl.moe_common",
        *_FAKE_TRITON,
    ):
        from atom.model_ops.fused_moe import mori_v2_prepare_finalize as mv2

    mv2._shared_experts_cls.cache_clear()
    try:
        with mock.patch.dict(sys.modules, {"aiter.ops.flydsl.shared_expert": None}):
            assert mv2._shared_experts_cls() is None
    finally:
        mv2._shared_experts_cls.cache_clear()
