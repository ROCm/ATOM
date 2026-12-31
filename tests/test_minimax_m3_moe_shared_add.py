# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""MiniMax-M3's MoE block on gfx1250: the routed scale and the shared expert's
add go to the last launch of the routed pass (`FusedMoE.forward_add_shared`) --
aiter's gather-reduce, or MegaMoE's combine under expert parallelism -- and are
applied exactly once, whether that launch takes them or not."""

import contextlib
import sys
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

ROWS, WIDTH = 6, 16
SCALE = 2.0


@pytest.fixture(scope="module")
def mods():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            moe=load("atom.model_ops.moe"),
            m3=load("atom.models.minimax_m3.model"),
            mori_v2=load("atom.model_ops.fused_moe.mori_v2_prepare_finalize"),
        )


class GatherReduce:
    """aiter's side: `moe_output_epilogue`'s contract and the experts whose last
    launch takes it (``takes``) or leaves it to the caller."""

    def __init__(self, takes):
        self.takes = takes
        self.pending = None
        self.launches = []

    @contextlib.contextmanager
    def moe_output_epilogue(self, addend, scale=1.0, before=None):
        self.pending = SimpleNamespace(addend=addend, scale=scale, consumed=False)
        try:
            yield self.pending
        finally:
            self.pending = None

    def experts(self, hidden_states, router_logits):
        """bf16 like the experts' output, so every step rounds."""
        self.launches.append("routed")
        out = (hidden_states * 3 + router_logits[:, :1]).to(torch.bfloat16)
        if self.takes and self.pending is not None:
            out = out * self.pending.scale + self.pending.addend
            self.pending.consumed = True
        return out


@pytest.fixture
def aiter_reduce(monkeypatch, request):
    reduce = GatherReduce(takes=request.param)
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.grouped_moe_gfx1250",
        SimpleNamespace(moe_output_epilogue=reduce.moe_output_epilogue),
    )
    return reduce


def _experts_layer(mods, monkeypatch, *, gfx1250=True, method=None, **attrs):
    """A FusedMoE with what the forward and `reduce_adds_shared` read."""
    moe = mods.moe
    layer = object.__new__(moe.FusedMoE)
    torch.nn.Module.__init__(layer)
    if method is None:
        method = object.__new__(moe.Mxfp4MoEMethod)
        method.is_gfx1250 = gfx1250
        method.use_triton = attrs.pop("use_triton", False)
        method.use_triton_ep = attrs.pop("use_triton_ep", False)
        method.fused_experts = None
        if attrs.pop("mega", False):
            kernel = object.__new__(mods.mori_v2.MoriV2ModularKernel)
            torch.nn.Module.__init__(kernel)
            method.fused_experts = kernel
    layer.quant_method = method
    layer._comm_fused_moe = attrs.pop("comm_fused", None)
    layer.sp_mega_moe = attrs.pop("sp_mega", None)
    layer.layer_name = "model.layers.3.block_sparse_moe.experts"
    layer.reduce_results = attrs.pop("reduce_results", False)
    layer.balance_router_logits = attrs.pop("balance_router_logits", None)
    dp_attention = attrs.pop("enable_dp_attention", False)
    layer.moe_parallel_config = SimpleNamespace(
        **{
            "use_ep": False,
            "dp_size": 1,
            "use_all2all_kernels": False,
            "pcp_merge": False,
            "dp_logical_ratio": 1,
            **attrs,
        }
    )
    config = SimpleNamespace(
        enable_dp_attention=dp_attention,
        compilation_config=SimpleNamespace(
            static_forward_context={layer.layer_name: layer}
        ),
    )
    monkeypatch.setattr(moe, "get_current_atom_config", lambda: config)
    return layer


def _inputs():
    gen = torch.Generator().manual_seed(0)
    x = torch.randn(ROWS, WIDTH, generator=gen).to(torch.bfloat16)
    logits = torch.randn(ROWS, 4, generator=gen).to(torch.bfloat16)
    shared = torch.randn(ROWS, WIDTH, generator=gen).to(torch.bfloat16)
    return x, logits, shared


@pytest.mark.parametrize("scale", [1.0, 0.3, SCALE])
@pytest.mark.parametrize("aiter_reduce", [True, False], indirect=True)
def test_scale_and_add_are_applied_once(mods, monkeypatch, aiter_reduce, scale):
    layer = _experts_layer(mods, monkeypatch)
    monkeypatch.setattr(layer, "forward_impl", aiter_reduce.experts, raising=False)
    x, logits, shared = _inputs()
    expect = aiter_reduce.experts(x, logits) * scale + shared

    out = layer.forward_add_shared(x, logits, shared, scale)

    assert torch.equal(out, expect)
    # Nothing is left for the next layer's gather-reduce to pick up.
    assert aiter_reduce.pending is None


@pytest.mark.parametrize("aiter_reduce", [True], indirect=True)
def test_routes_on_the_balanced_logits_forward_uses(mods, monkeypatch, aiter_reduce):
    table = torch.arange(4.0 * (ROWS + 2)).view(ROWS + 2, 4)
    layer = _experts_layer(mods, monkeypatch, balance_router_logits=table)
    monkeypatch.setattr(layer, "forward_impl", aiter_reduce.experts, raising=False)
    x, logits, shared = _inputs()
    balanced = table[:ROWS].to(torch.bfloat16)

    out = layer.forward_add_shared(x, logits, shared, SCALE)

    assert torch.equal(out, aiter_reduce.experts(x, balanced) * SCALE + shared)


@pytest.mark.parametrize(
    "why_not",
    [
        {"gfx1250": False},
        {"use_triton": True},
        # Expert parallelism over another transport than MegaMoE's.
        {"use_ep": True},
        # The experts run the whole DP group's rows; the shared output is this rank's.
        {"dp_size": 2, "enable_dp_attention": True},
        # The output is summed or split after the pass.
        {"reduce_results": True},
        {"pcp_merge": True},
        {"dp_logical_ratio": 2},
        # Another quantization ends in another kernel.
        {"method": SimpleNamespace(is_gfx1250=True, use_triton=False)},
    ],
    ids=str,
)
def test_the_gather_reduce_takes_them_on_gfx1250_over_own_rows(
    mods, monkeypatch, why_not
):
    assert _experts_layer(mods, monkeypatch).reduce_adds_shared()
    # DP without DP attention: every rank is an engine of its own.
    assert _experts_layer(mods, monkeypatch, dp_size=2).reduce_adds_shared()
    assert not _experts_layer(mods, monkeypatch, **why_not).reduce_adds_shared()


@pytest.mark.parametrize(
    "why_not",
    [
        {"gfx1250": False},
        {"use_triton_ep": True},
        {"reduce_results": True},
        {"pcp_merge": True},
        # These choose their steps by the row count.
        {"comm_fused": SimpleNamespace(supports=lambda rows: False)},
        {"sp_mega": SimpleNamespace(runs=lambda rows: False)},
    ],
    ids=lambda case: "-".join(case),
)
def test_megamoes_combine_takes_them_under_expert_parallelism(
    mods, monkeypatch, why_not
):
    ep = {"use_ep": True, "mega": True, "dp_size": 4, "use_all2all_kernels": True}
    assert _experts_layer(mods, monkeypatch, **ep).reduce_adds_shared()
    assert not _experts_layer(mods, monkeypatch, **ep, **why_not).reduce_adds_shared()


def test_megamoes_combine_is_handed_both(mods, monkeypatch):
    """Down to MegaMoE's own call, with no event to wait for; a call that asks
    for no scale names none, so it runs on an AITER without the argument."""
    layer = _experts_layer(mods, monkeypatch, use_ep=True, mega=True, dp_size=4)
    x, logits, shared = _inputs()
    calls = []

    def mega(hidden_states, *_args, **kwargs):
        calls.append(kwargs)
        return hidden_states

    kernel = layer.quant_method.fused_experts
    kernel.prepare_finalize = SimpleNamespace(
        mega=mega, num_dispatchers=lambda: 4, combine_wire_for_step=lambda: "bf16"
    )
    mega.max_tokens_per_rank = 64
    monkeypatch.setattr(type(kernel), "_assert_recipe_matches", lambda *_: None)
    monkeypatch.setattr(type(kernel), "_recv_bound", lambda self, rows: None)
    monkeypatch.setattr(mods.moe, "pass_scheduled_tokens_gpu", lambda rows: None)
    monkeypatch.setattr(
        mods.moe, "get_dp_group", lambda: SimpleNamespace(world_size=4), raising=False
    )
    monkeypatch.setattr(
        mods.moe,
        "get_forward_context",
        lambda: SimpleNamespace(context=SimpleNamespace(pcp_split=False)),
    )
    routes = torch.ones(ROWS, 4), torch.zeros(ROWS, 4, dtype=torch.int32)
    method = type(layer.quant_method)
    monkeypatch.setattr(method, "select_experts", lambda *_: routes)
    monkeypatch.setattr(method, "place_experts", lambda self, layer, w, i, _: (w, i))
    monkeypatch.setattr(method, "fused_moe_extra_args", lambda *_: {})
    for name, value in {
        "quant_type": None,
        "hidden_pad": 0,
        "intermediate_pad": 0,
        "use_triton_decode": False,
        "use_flydsl_herd": False,
        "act_quant": None,
    }.items():
        setattr(layer.quant_method, name, value)
    for name in (
        "w13_weight w2_weight w13_weight_scale w2_weight_scale w13_input_scale "
        "w2_input_scale w13_bias w2_bias expert_mask expert_map activation"
    ).split():
        setattr(layer, name, None)
    layer.global_num_experts, layer.prefix = 128, "experts"
    layer.apply_router_weight_on_input = False
    layer.expert_pass = layer._run_experts

    layer.forward_add_shared(x, logits, shared, SCALE)
    layer.forward_add_shared(x, logits, shared, 1.0)

    assert [call["shared_add"] is shared for call in calls] == [True, True]
    assert [call["shared_ready"] for call in calls] == [None, None]
    assert calls[0]["routed_scale"] == SCALE and "routed_scale" not in calls[1]


def _block(mods, monkeypatch, *, takes_shared, n_shared_experts=1, tp_mega=False):
    """MiniMax-M3's MoE block through its constructor over a recorded FusedMoE
    and shared expert."""
    m3 = mods.m3
    seen = []

    class Experts(torch.nn.Module):
        num_fused_shared_experts = 0
        routing_folds_routed_scale = False
        quant_method = None

        def __init__(self, **_kwargs):
            super().__init__()

        def reduce_adds_shared(self):
            return takes_shared

        def forward(self, hidden_states, router_logits):
            seen.append("experts")
            return hidden_states + 1

        def forward_add_shared(self, hidden_states, router_logits, shared, scale):
            seen.append("experts + shared")
            return (hidden_states + 1) * scale + shared

    class Shared(torch.nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()

        def forward(self, hidden_states):
            seen.append("shared")
            return hidden_states * 5

    monkeypatch.setattr(m3, "FusedMoE", Experts)
    monkeypatch.setattr(m3, "MiniMaxM3MLP", Shared)
    monkeypatch.setattr(m3, "ReplicatedLinear", lambda *_a, **_k: torch.nn.Identity())
    monkeypatch.setattr(m3, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(m3, "_tp_mega_layer", lambda config, layer_id: tp_mega)
    monkeypatch.setattr(m3, "_check_tp_mega_activation", lambda config: None)
    monkeypatch.setattr(m3, "_register_tp_mega_block", lambda block, prefix: None)
    config = SimpleNamespace(
        num_local_experts=128,
        num_experts_per_tok=4,
        hidden_size=WIDTH,
        intermediate_size=8,
        n_shared_experts=n_shared_experts,
        routed_scaling_factor=SCALE,
    )
    block = m3.MiniMaxM3MoE(config, layer_id=3)
    # The experts' transport is bound between construction and this.
    assert block.reduce_adds_shared is False
    block.post_load()
    return block, seen


def test_block_hands_the_shared_output_to_the_routed_pass(mods, monkeypatch):
    x = _inputs()[0]
    fused, fused_ops = _block(mods, monkeypatch, takes_shared=True)
    plain, plain_ops = _block(mods, monkeypatch, takes_shared=False)

    assert torch.equal(fused(x), plain(x))
    assert torch.equal(fused(x), (x + 1) * SCALE + x * 5)
    # The shared expert runs before the launch that adds its output.
    assert fused_ops[:2] == ["shared", "experts + shared"]
    assert sorted(plain_ops) == ["experts", "shared"]


@pytest.mark.parametrize("block", [{"n_shared_experts": 0}, {"tp_mega": True}], ids=str)
def test_block_keeps_its_combine_elsewhere(mods, monkeypatch, block):
    """No separate shared expert to add, or a TP MegaMoE block, whose kernels
    add it themselves."""
    built, seen = _block(mods, monkeypatch, takes_shared=True, **block)
    built._forward(_inputs()[0])
    assert "experts + shared" not in seen
