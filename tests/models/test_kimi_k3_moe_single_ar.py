# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""One reduction, destinations and input views through production MoE paths."""

from types import SimpleNamespace

import pytest
import test_kimi_k3_moe_front_merge as front_tests
import torch
from torch.library import Library

make_block = front_tests.make_block
modules = front_tests.modules


class _Method:
    apply_takes_out = False
    takes_views = False

    def __init__(self, config):
        self.calls = []

    def create_weights(self, **kwargs):
        pass

    def select_experts(self, layer, x, logits):
        return logits, logits.long()

    def place_experts(self, layer, weights, ids, gathered):
        return weights, ids

    def apply(self, *, x, topk_weights, **kwargs):
        self.calls.append((x, kwargs))
        y = x + topk_weights.sum(-1, keepdim=True)
        return y if kwargs.get("out") is None else kwargs["out"].copy_(y)


@pytest.fixture
def real_experts(modules, monkeypatch):
    """Construct FusedMoE normally; substitute only quantized kernel execution."""
    moe = modules.moe
    config = SimpleNamespace(
        torch_dtype=torch.bfloat16,
        fake_eplb=False,
        enable_dp_attention=False,
        max_num_batched_tokens=128,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(moe, "get_dp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(moe, "UnquantizedFusedMoEMethod", _Method)
    monkeypatch.setattr(
        moe,
        "is_rocm_aiter_fusion_shared_expert_enabled_for_quant_config",
        lambda *args, **kwargs: False,
    )
    monkeypatch.setattr(
        moe.FusedMoEParallelConfig,
        "make",
        lambda tp, dp, cfg: moe.FusedMoEParallelConfig(tp, dp, 1, 0, 0, 0, False, 1),
    )
    step = SimpleNamespace(is_dummy_run=False, pcp_split=False)
    monkeypatch.setattr(
        moe, "get_forward_context", lambda: SimpleNamespace(context=step)
    )
    monkeypatch.setattr(moe, "pass_scheduled_tokens_gpu", lambda rows: None)
    layer = moe.FusedMoE(6, 2, 8, 16, tp_size=2, dp_size=1, prefix="cpu.experts")
    return layer


@pytest.mark.parametrize("tokens", [1, 16, 128])
@pytest.mark.parametrize("tp", [1, 2])
def test_one_reduction_preserves_nonlinear_tail(
    make_block, real_experts, modules, monkeypatch, tokens, tp
):
    block = make_block(tp=tp)
    block.load()
    block.moe.experts = real_experts
    block.moe.routed_expert_norm.fn = lambda x: (x.float().square() / 64 + 1).bfloat16()
    reductions = []

    def reduce(x):
        reductions.append(x.clone())
        return x * 2

    monkeypatch.setattr(modules.kimi, "tensor_model_parallel_all_reduce", reduce)
    x = torch.arange(tokens * 16).reshape(tokens, 16).remainder(3).bfloat16()
    actual = block.moe(x)
    one = list(reductions)
    reductions.clear()
    monkeypatch.setattr(
        block.moe.shared_experts.down_proj, "supports_out", lambda: False
    )
    expected = block.moe(x)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    if tp == 1:
        assert not one and not reductions
    else:
        assert len(one) == 1 and len(reductions) == 2
        torch.testing.assert_close(
            one[0], torch.cat([x.flatten() for x in reductions]), rtol=0, atol=0
        )


@pytest.mark.parametrize("takes_out", [False, True])
@pytest.mark.parametrize("path", ["plain", "repeated", "dp", "sp"])
def test_destination_handles_direct_and_fallback_results(
    real_experts, modules, monkeypatch, takes_out, path
):
    layer = real_experts
    layer.quant_method.apply_takes_out = takes_out
    if path == "repeated":
        layer.moe_parallel_config.dp_logical_ratio = 2
    elif path == "dp":
        monkeypatch.setattr(
            modules.moe, "get_dp_group", lambda: SimpleNamespace(world_size=2)
        )
        layer.forward_impl_graph = lambda x, logits, **kwargs: x * 3
    elif path == "sp":
        layer.sp_mega_moe = SimpleNamespace(
            runs=lambda rows: True, forward=lambda layer, x, logits: x * 4
        )
    x, logits = torch.ones(3, 8).bfloat16(), torch.ones(3, 2).bfloat16()
    expected = layer(x, logits)
    out = torch.full_like(x, float("nan"))
    assert layer(x, logits, out=out) is out
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    if path in ("plain", "repeated"):
        assert layer.quant_method.calls[-1][1].get("out") is (
            out if takes_out and path == "plain" else None
        )


@pytest.mark.parametrize("bad", ["shape", "dtype", "strided", "input", "router"])
def test_destination_rejects_mismatch_and_overlap(real_experts, bad):
    x = torch.ones(3, 8).bfloat16()
    logits = torch.ones(3, 8).bfloat16()
    out = {
        "shape": torch.empty(3, 9).bfloat16(),
        "dtype": torch.empty(3, 8),
        "strided": torch.empty(8, 3).bfloat16().T,
        "input": x,
        "router": logits,
    }[bad]
    with pytest.raises(ValueError, match="MoE output"):
        real_experts(x, logits, out=out)
    assert not real_experts.quant_method.calls


_LIB = Library("atom_kimi_moe_output_test", "FRAGMENT")


@pytest.mark.parametrize("view", [False, True])
def test_destination_op_survives_aot_functionalization(
    real_experts, modules, monkeypatch, view
):
    from atom.utils.custom_register import direct_register_custom_op

    moe = modules.moe
    schema = torch.ops.aiter.moe_forward_into_output.default._schema
    mutates = [
        arg.name
        for arg in schema.arguments
        if arg.alias_info and arg.alias_info.is_write
    ]
    assert mutates == ["out"]
    op = direct_register_custom_op(
        "into_output",
        moe.moe_forward_into_output,
        mutates,
        fake_impl=moe.moe_forward_into_output_fake,
        target_lib=_LIB,
        dispatch_key="CPU",
    )
    monkeypatch.setattr(moe, "moe_forward_into_output_op", op)
    x = torch.ones(3, 24 if view else 8).bfloat16()
    logits = torch.ones(3, 2).bfloat16()
    seen = _direct_mxfp4(real_experts, modules, monkeypatch) if view else None

    def run(x, logits):
        if view:
            x = x[:, 8:16]
        out = torch.empty_like(x)
        return real_experts(x, logits, out=out) + 1

    compiled = torch.compile(run, backend="aot_eager", fullgraph=True)
    try:
        torch.testing.assert_close(compiled(x, logits), run(x, logits), rtol=0, atol=0)
        if view:
            assert (
                seen[0][0].untyped_storage().data_ptr()
                == x.untyped_storage().data_ptr()
            )
    finally:
        torch._dynamo.reset()


def _direct_mxfp4(layer, modules, monkeypatch):
    """Keep the production MXFP4 apply method and observe its external kernel."""
    moe = modules.moe
    method = object.__new__(moe.Mxfp4MoEMethod)
    method.use_triton = method.use_triton_decode = method.use_triton_ep = False
    method.use_flydsl_herd = method.is_guinterleave = method.fp8_activations = False
    method.fused_experts = None
    method.quant_type = moe.QuantType.per_1x32
    method.select_experts = lambda layer, x, logits: (logits, logits.long())
    method.place_experts = lambda layer, weights, ids, gathered: (weights, ids)
    layer.quant_method = method
    for name in (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "w13_bias",
        "w2_bias",
    ):
        setattr(layer, name, None)
    seen = []

    def fused(x, w1, w2, weights, ids, **kwargs):
        seen.append((x, kwargs))
        value = x + weights.sum(-1, keepdim=True)
        out = kwargs.get("output")
        return value if out is None else out.copy_(value)

    monkeypatch.setattr(moe, "fused_moe", fused)
    return seen


@pytest.mark.parametrize(
    "layout", ["aligned", "misaligned", "row_stride", "columns", "overlap"]
)
def test_input_views_reach_direct_mxfp4_unchanged(
    real_experts, modules, monkeypatch, layout
):
    seen = _direct_mxfp4(real_experts, modules, monkeypatch)
    owner = torch.arange(3 * 24).reshape(3, 24).bfloat16()
    x = {
        "aligned": owner[:, 8:16],
        "misaligned": owner[:, 1:9],
        "row_stride": owner.flatten()[:69].view(3, 23)[:, 8:16],
        "columns": owner[:, :16:2],
        "overlap": owner.as_strided((3, 8), (4, 1)),
    }[layout]
    logits = torch.ones(3, 2).bfloat16()
    out = torch.empty(3, 8).bfloat16()
    actual = real_experts(x, logits, out=out)
    torch.testing.assert_close(actual, x + 2, rtol=0, atol=0)
    assert seen[0][1]["output"] is out
    # AITER's fused_moe decides which views it takes and copies the rest.
    assert seen[0][0] is x


def test_merged_front_view_reaches_production_mxfp4(
    make_block, real_experts, modules, monkeypatch
):
    block = make_block(tp=2, experts=8)
    block.load()
    block.moe.experts = real_experts
    seen = _direct_mxfp4(real_experts, modules, monkeypatch)
    x = torch.ones(16, 16).bfloat16()
    actual = block.moe(x)
    latent = seen[0][0]
    assert not latent.is_contiguous()
    assert (
        latent.untyped_storage().data_ptr()
        == block.seen["gate_up"].untyped_storage().data_ptr()
    )
    block.moe.front_proj.merged_weight = None
    torch.testing.assert_close(actual, block.moe(x), rtol=0, atol=0)


class _Gathered(Exception):
    pass


@pytest.mark.parametrize("gather", ["dp", "pcp"])
def test_gathers_pack_contiguous_rows(real_experts, modules, monkeypatch, gather):
    """A DP/PCP gather sends `numel()` contiguous elements from `data_ptr()`,
    so the rows it packs are dense even when the caller passed a view."""
    moe = modules.moe
    _direct_mxfp4(real_experts, modules, monkeypatch)
    real_experts.quant_method.routed_rows_wire = None
    packed = []

    def pack(wire, hidden_states, *rest):
        packed.append(hidden_states)
        raise _Gathered

    monkeypatch.setattr(moe, "pack_routed_rows", pack)
    if gather == "dp":
        monkeypatch.setattr(moe, "get_dp_group", lambda: SimpleNamespace(world_size=2))
        real_experts.moe_parallel_config.dp_size = 2
        moe.get_forward_context().context.running_tokens_are_unified = True
        moe.get_current_atom_config().enable_dp_attention = True
    else:
        real_experts.moe_parallel_config.pcp_merge = True
        moe.get_forward_context().context.pcp_split = True
        monkeypatch.setattr(moe, "get_pcp_group", lambda: SimpleNamespace(world_size=2))
    x = torch.arange(3 * 24).reshape(3, 24).bfloat16()[:, 8:16]
    with pytest.raises(_Gathered):
        real_experts.forward_impl(x, torch.ones(3, 2).bfloat16())
    assert packed[0].is_contiguous()
    torch.testing.assert_close(packed[0], x, rtol=0, atol=0)


def test_sp_mega_moe_gets_contiguous_rows(real_experts, modules, monkeypatch):
    _direct_mxfp4(real_experts, modules, monkeypatch)
    seen = []
    real_experts.sp_mega_moe = SimpleNamespace(
        runs=lambda rows: True,
        forward=lambda layer, x, logits: seen.append(x) or x,
    )
    x = torch.ones(3, 24).bfloat16()[:, 8:16]
    real_experts.forward_impl(x, torch.ones(3, 2).bfloat16())
    assert seen[0].is_contiguous()


def test_split_pass_does_not_take_the_destination(real_experts, modules, monkeypatch):
    """A split PCP pass runs the experts on gathered rows, so the caller's
    local-row `out` must not reach them."""
    moe = modules.moe
    _direct_mxfp4(real_experts, modules, monkeypatch)
    real_experts.quant_method.routed_rows_wire = None
    real_experts.moe_parallel_config.pcp_merge = True
    moe.get_forward_context().context.pcp_split = True
    monkeypatch.setattr(moe, "pack_routed_rows", lambda wire, *rows: rows)
    monkeypatch.setattr(moe, "get_pcp_group", lambda: SimpleNamespace(world_size=1))
    monkeypatch.setattr(moe, "gather_rows", lambda fn, rows: rows)
    monkeypatch.setattr(moe, "reassign_gathered_shared_ids", lambda *a: None)
    monkeypatch.setattr(moe, "tbo_on_comm", lambda fn, *a: fn(*a))
    monkeypatch.setattr(moe, "pcp_reduce_scatter", lambda x: x)
    monkeypatch.setattr(moe, "sp_is_enabled", lambda: False)
    kwargs = []
    real_experts.quant_method.apply = lambda **kw: kwargs.append(kw) or kw["x"]
    x = torch.ones(3, 8).bfloat16()
    real_experts._run_experts(
        x,
        torch.ones(3, 2),
        torch.zeros(3, 2, dtype=torch.long),
        out=torch.empty_like(x),
    )
    assert "out" not in kwargs[0]


@pytest.mark.parametrize(
    "receiver", ["triton", "triton_ep", "modular", "mega", "unquantized", "fp8"]
)
def test_only_direct_mxfp4_takes_views(real_experts, modules, monkeypatch, receiver):
    """Only the direct fused_moe call takes a row view; every other receiver
    declares `takes_views` False, so the merged front copies for it."""
    moe = modules.moe
    _direct_mxfp4(real_experts, modules, monkeypatch)
    method = real_experts.quant_method
    assert method.takes_views
    if receiver == "triton":
        method.use_triton = True
    elif receiver == "triton_ep":
        method.use_triton_ep = True
    elif receiver == "modular":
        method.fused_experts = lambda **kwargs: None
    elif receiver == "mega":
        method.__class__ = moe.MegaMxfp4MoEMethod
        method.fused_experts = lambda **kwargs: None
    else:
        cls = {
            "unquantized": next(
                c
                for c in moe.FusedMoEMethodBase.__subclasses__()
                if c.__name__ == "UnquantizedFusedMoEMethod"
            ),
            "fp8": moe.Fp8MoEMethod,
        }[receiver]
        method = object.__new__(cls)
    assert not method.takes_views


def test_direct_mxfp4_passes_output_only_when_given(real_experts, modules, monkeypatch):
    seen = _direct_mxfp4(real_experts, modules, monkeypatch)
    x, logits = torch.ones(3, 8).bfloat16(), torch.ones(3, 2).bfloat16()
    real_experts(x, logits)
    assert "output" not in seen[-1][1]
    out = torch.empty_like(x)
    real_experts(x, logits, out=out)
    assert seen[-1][1]["output"] is out
