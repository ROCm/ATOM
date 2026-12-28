# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Real MoE construction/loading with small CPU tensors and observed consumers."""

from contextlib import nullcontext
from enum import Enum
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from aiter_stub import atom_without_aiter
from torch import nn


@pytest.fixture(scope="module")
def modules():
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            kimi=load("atom.models.kimi_k3.model"),
            ops=load("atom.model_ops.kimi_k3"),
            linear=load("atom.model_ops.linear"),
            loader=load("atom.model_loader.loader"),
            dispatch=load("atom.model_ops.module_dispatch_ops"),
            moe=load("atom.model_ops.moe"),
        )


class _Kernel(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()
        self.fn = lambda x: x
        self.takes_views = True
        self.given = kwargs

    def forward(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


@pytest.fixture
def make_block(modules, monkeypatch):
    kimi = modules.kimi
    for name in ("FusedMoE", "RMSNorm"):
        monkeypatch.setattr(kimi, name, _Kernel)
    monkeypatch.setenv("ATOM_LOADER_NUM_THREADS", "1")
    monkeypatch.setenv("ATOM_LOADER_STRICT_COVERAGE", "1")
    monkeypatch.setenv("ATOM_DUAL_STREAM_MOE_TOKEN_THRESHOLD", "0")
    config = SimpleNamespace(
        enable_tbo=False,
        compilation_config=SimpleNamespace(static_forward_context={}),
    )
    monkeypatch.setattr(kimi, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(modules.dispatch, "get_current_atom_config", lambda: config)
    monkeypatch.setattr(
        torch.ops.aiter,
        "maybe_dual_stream_split_forward",
        modules.dispatch.maybe_dual_stream_split_forward,
    )
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(kimi, "tensor_model_parallel_all_reduce", lambda x: x * 2)
    seen, gemms = {}, []

    def mm(x, weight, bias=None, otype=None, out=None, **kwargs):
        gemms.append(weight)
        value = F.linear(x.double(), weight.double(), bias).to(otype or x.dtype)
        return value if out is None else out.copy_(value)

    def situ(x, beta, linear_beta, quant=False, **kwargs):
        seen["gate_up"] = x
        gate, up = x.chunk(2, dim=-1)
        return gate - up, None

    for module in (kimi, modules.linear):
        if hasattr(module, "tgemm"):
            monkeypatch.setattr(module, "tgemm", SimpleNamespace(mm=mm))
    monkeypatch.setattr(modules.ops, "situ_and_mul_maybe_quant", situ)

    def make(tp=1, shared=2, latent=8, experts=6):
        group = SimpleNamespace(rank_in_group=0, world_size=tp, rank=0)
        monkeypatch.setattr(modules.linear, "get_tp_group", lambda: group)
        monkeypatch.setattr(kimi, "get_tensor_model_parallel_world_size", lambda: tp)
        hf = SimpleNamespace(
            hidden_size=16,
            num_hidden_layers=1,
            num_experts=experts,
            num_experts_per_token=2,
            routed_expert_hidden_size=latent,
            moe_intermediate_size=8,
            num_shared_experts=shared,
            moe_renormalize=True,
            moe_router_activation_func="sigmoid",
            latent_moe_use_norm=True,
            rms_norm_eps=1e-6,
            hidden_act="situ",
        )
        moe = kimi.KimiSparseMoeBlock(hf, prefix="layers.1.block_sparse_moe")
        # Production reaches the merged front only eagerly, inside the opaque
        # dual-stream op (`single_stream_split_moe_forward`); model that call.
        moe.traced_forward = moe.forward
        moe.forward = lambda x: moe.split_moe_forward(x)
        generator = torch.Generator().manual_seed(0)
        checkpoint = {}
        for name, param in moe.named_parameters():
            param.data.copy_(torch.randint(-2, 3, param.shape, generator=generator))
            weight = param.detach().clone()
            owner = moe.get_submodule(name.rsplit(".", 1)[0])
            if getattr(owner, "tp_dim", None) == 0:
                weight = torch.cat(
                    [part.repeat(tp, 1) for part in weight.chunk(2, dim=0)]
                )
            elif getattr(owner, "tp_dim", None) == 1:
                weight = weight.repeat(1, tp)
            checkpoint[name] = weight

        def experts(x, logits, out=None):
            seen["routed_input"], seen["router_logits"] = x, logits
            value = x + logits.sum(-1, keepdim=True)
            return value if out is None else out.copy_(value)

        moe.experts.fn = experts
        monkeypatch.setattr(
            modules.loader,
            "safetensors_weights_iterator",
            lambda *args, **kwargs: iter(checkpoint.items()),
        )

        def load(plugin=False):
            if plugin:
                return modules.loader.load_model_in_plugin_mode(
                    moe,
                    SimpleNamespace(
                        hf_config=hf,
                        load_dummy=None,
                        plugin_config=SimpleNamespace(
                            is_plugin_mode=True,
                            is_vllm=True,
                            model_config=SimpleNamespace(model="cpu-checkpoint"),
                        ),
                    ),
                )
            return modules.loader.load_model(moe, "cpu-checkpoint", hf)

        return SimpleNamespace(
            moe=moe, load=load, checkpoint=checkpoint, seen=seen, gemms=gemms
        )

    return make


def test_the_experts_know_their_layer(make_block):
    # By this id EPLB finds, places and moves a layer's experts.
    assert make_block().moe.experts.given["layer_id"] == 1


def _run(block, tokens=5, method="split_moe_forward", dtype=torch.bfloat16):
    block.seen.clear()
    block.gemms.clear()
    x = torch.arange(tokens * 16).reshape(tokens, 16).remainder(5).sub(2).to(dtype)
    out = getattr(block.moe, method)(x)
    return out, dict(block.seen), list(block.gemms)


@pytest.mark.parametrize("tp,plugin", [(1, False), (8, False), (1, True)])
@pytest.mark.parametrize("tokens", [1, 16, 128])
def test_loaded_front_feeds_real_consumers(make_block, tp, plugin, tokens):
    block = make_block(tp=tp)
    moe = block.moe
    want, want_seen, before = _run(block, tokens)
    params = dict(moe.named_parameters())
    names = set(moe.state_dict())
    assert block.load(plugin) == names
    merged = moe.front_proj.merged_weight
    assert merged is not None
    assert dict(moe.named_parameters()).keys() == params.keys()
    assert all(moe.get_parameter(name) is param for name, param in params.items())
    assert set(moe.state_dict()) == names
    start = 0
    for linear in moe.front_proj.linears():
        weight = linear.weight
        assert weight.untyped_storage().data_ptr() == merged.data_ptr()
        assert weight.storage_offset() == start * 16
        start += weight.shape[0]
    assert merged.shape == (start, 16)
    actual, seen, after = _run(block, tokens, method="forward")
    assert len(after) == len(before) - 2
    assert sum(w is merged for w in after) == 1
    for key in want_seen:
        torch.testing.assert_close(seen[key], want_seen[key], rtol=0, atol=0)
    assert (
        seen["routed_input"].untyped_storage().data_ptr()
        == seen["gate_up"].untyped_storage().data_ptr()
    )
    for got, expected in zip(actual, want):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    moe.front_proj.process_weights_after_loading()
    assert moe.front_proj.merged_weight is merged
    block.checkpoint["gate.weight"].fill_(1)
    block.load(plugin)
    assert moe.front_proj.merged_weight is merged
    _, reloaded, _ = _run(block, tokens)
    torch.testing.assert_close(
        reloaded["router_logits"],
        F.linear(
            torch.arange(tokens * 16).reshape(tokens, 16).remainder(5).sub(2).float(),
            torch.ones(6, 16),
        ).bfloat16(),
        rtol=0,
        atol=0,
    )


@pytest.mark.parametrize("plugin", [False, True])
def test_child_padding_hook_runs_before_front_merge(make_block, plugin):
    block = make_block()
    want, _, before = _run(block)
    block.moe.gate.output_row_alignment = 4
    block.load(plugin)
    assert block.moe.gate.is_output_padded
    assert block.moe.front_proj.merged_weight is None
    actual, seen, after = _run(block)
    assert len(after) == len(before)
    assert seen["router_logits"].shape == (5, 6)
    for got, expected in zip(actual, want):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "change",
    ["quantized", "native", "bias", "dtype", "strided", "shape", "reduce", "subclass"],
)
def test_unsupported_linear_keeps_its_dispatch(make_block, modules, change):
    block = make_block()
    linear = block.moe.gate
    if change == "quantized":
        linear.quant_type = modules.kimi.QuantType.per_Token
    elif change == "native":
        linear.native_a8_group_rows = 32
    elif change == "bias":
        linear.bias = nn.Parameter(torch.zeros(6))
    elif change == "dtype":
        linear.weight.data = linear.weight.float()
    elif change == "strided":
        linear.weight.data = linear.weight.T.contiguous().T
    elif change == "shape":
        linear.output_size += 1
    elif change == "reduce":
        linear.reduce_results = True
    else:

        class CustomLinear(type(linear)):
            pass

        linear.__class__ = CustomLinear
    block.moe.front_proj.process_weights_after_loading()
    assert block.moe.front_proj.merged_weight is None
    # The unsupported backend remains responsible for this projection.
    linear.forward = lambda x: x.new_full((x.shape[0], 6), 7)
    _, seen, gemms = _run(block)
    assert torch.equal(seen["router_logits"], torch.full((5, 6), 7).bfloat16())
    assert len(gemms) == 4


def test_plugin_enum_and_non_bf16_input(make_block, modules):
    block = make_block()
    block.load(plugin=True)
    block.moe.front_proj.merged_weight = None
    plugin_quant = Enum("PluginQuant", {"No": modules.kimi.QuantType.No.value})
    for linear in block.moe.front_proj.linears():
        linear.quant_type = plugin_quant.No
    block.moe.front_proj.process_weights_after_loading()
    merged = block.moe.front_proj.merged_weight
    assert merged is not None
    _, _, gemms = _run(block, dtype=torch.float16)
    assert len(gemms) == 5
    assert all(w is not merged for w in gemms)


@pytest.mark.parametrize("shared,latent", [(0, 8), (2, None)])
def test_other_moe_configurations_keep_original_path(make_block, shared, latent):
    block = make_block(shared=shared, latent=latent)
    assert block.moe.front_proj is None
    want, _, _ = _run(block)
    block.load()
    actual, _, _ = _run(block)
    for got, expected in zip(actual, want):
        if expected is None:
            assert got is None
        else:
            torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_dual_stream_consumer_keeps_reading_merged_storage(make_block, monkeypatch):
    block = make_block(tp=8)
    stream = SimpleNamespace(wait_stream=lambda other: None)
    block.moe.alt_stream = stream
    monkeypatch.setattr(torch.cuda, "current_stream", lambda: stream)
    monkeypatch.setattr(torch.cuda, "stream", lambda other: nullcontext())
    monkeypatch.setattr(torch.Tensor, "record_stream", lambda self, other: None)
    x = torch.ones(5, 16).bfloat16()

    def run():
        block.gemms.clear()
        return block.moe._dual_stream_split(x)

    want = run()
    block.load()
    actual = run()
    torch.testing.assert_close(actual, want, rtol=0, atol=0)
    assert len(block.gemms) == 5
    assert all(w is not block.moe.front_proj.merged_weight for w in block.gemms)


def test_row_sharded_moe_keeps_the_split_front(make_block):
    """The TP8 row tail (`row_sharded_moe`, >= 4096 rows) keeps main's three
    projections: the merged GEMM is slower there. Same rows as unmerged."""
    block = make_block(tp=2)
    block.load()
    moe = block.moe
    x = torch.randint(-2, 3, (8, 16)).bfloat16()
    rows = SimpleNamespace(scatter=lambda t: t * 2, gather=lambda t: t)
    prefix = torch.ones(8, 16).bfloat16()
    block.gemms.clear()
    actual = moe.row_sharded_moe(x, rows, prefix)
    assert not any(w is moe.front_proj.merged_weight for w in block.gemms)
    split_gemms = len(block.gemms)
    moe.front_proj.merged_weight = None
    block.gemms.clear()
    torch.testing.assert_close(
        actual, moe.row_sharded_moe(x, rows, prefix), rtol=0, atol=0
    )
    assert len(block.gemms) == split_gemms


@pytest.mark.parametrize("takes_views", [True, False])
def test_latent_view_reaches_only_view_taking_experts(make_block, takes_views):
    """The merged front hands the experts its latent row view only when the
    experts layer takes views; any other layer gets dense rows."""
    block = make_block(tp=2)
    block.load()
    block.moe.experts.takes_views = takes_views
    x = torch.randint(-2, 3, (4, 16)).bfloat16()
    expected = block.moe(x)
    latent = block.seen["routed_input"]
    assert latent.is_contiguous() is not takes_views
    block.moe.front_proj.merged_weight = None
    torch.testing.assert_close(expected, block.moe(x), rtol=0, atol=0)


def test_experts_are_asked_about_views_once(make_block):
    """The first merged step decides whether the latent view goes to the
    experts; later steps reuse that answer instead of asking again."""
    block = make_block(tp=2)
    block.load()
    x = torch.randint(-2, 3, (4, 16)).bfloat16()
    block.moe(x)
    del block.moe.experts.takes_views
    block.moe(x)
    assert not block.seen["routed_input"].is_contiguous()


@pytest.mark.parametrize("rows", [4095, 4096])
def test_front_merge_stops_at_the_row_bound(make_block, modules, rows):
    """The merged GEMM runs below `_FRONT_MERGE_MAX_ROWS` only; at the bound
    and above, the three split projections give the same output."""
    block = make_block(tp=2)
    block.load()
    moe = block.moe
    assert modules.kimi._FRONT_MERGE_MAX_ROWS == 4096
    x = torch.randint(-2, 3, (rows, 16)).bfloat16()
    block.gemms.clear()
    actual = moe(x)
    used = any(w is moe.front_proj.merged_weight for w in block.gemms)
    assert used == (rows < 4096)
    moe.front_proj.merged_weight = None
    torch.testing.assert_close(actual, moe(x), rtol=0, atol=0)


@pytest.mark.parametrize(
    "tp, switch, bound",
    [
        (1, "ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE", 2944),
        (1, "ATOM_KIMI_K3_FUSED_LAUNCHES", 2944),
        (1, None, 4096),
        (2, "ATOM_KIMI_K3_FUSED_LAUNCHES", 4096),
    ],
)
def test_tp1_has_a_row_bound_of_its_own(
    make_block, modules, monkeypatch, tp, switch, bound
):
    """Only beside the switches that need it: without them every width keeps 4096."""
    for name in (
        "ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE",
        "ATOM_KIMI_K3_FUSED_LAUNCHES",
    ):
        monkeypatch.setenv(name, "1" if name == switch else "0")
    block = make_block(tp=tp)
    block.load()
    for rows in (bound - 1, bound):
        x = torch.zeros(rows, 16, dtype=torch.bfloat16)
        assert modules.kimi._front_merged(block.moe, x) == (rows < bound)


def test_traced_forward_keeps_the_split_front(make_block):
    """Without the opaque dual-stream op, `forward` is traced, where a row
    bound would freeze at compile time, so it always runs the split front."""
    block = make_block(tp=2)
    block.load()
    moe = block.moe
    assert not moe._use_dual_stream
    x = torch.randint(-2, 3, (8, 16)).bfloat16()
    block.gemms.clear()
    actual = moe.traced_forward(x)
    assert not any(w is moe.front_proj.merged_weight for w in block.gemms)
    torch.testing.assert_close(sum(actual), sum(moe(x)), rtol=0, atol=0)


def test_dual_stream_op_targets_keep_the_merged_front(make_block):
    """Both eager dual-stream op targets decide merged/split per step."""
    block = make_block(tp=2)
    block.load()
    moe = block.moe
    x = torch.randint(-2, 3, (8, 16)).bfloat16()
    for run in (moe.single_stream_moe_forward, moe.single_stream_split_moe_forward):
        block.gemms.clear()
        run(x)
        assert any(w is moe.front_proj.merged_weight for w in block.gemms)


@pytest.mark.parametrize("takes_views", [True, False])
def test_single_stream_op_runs_the_merged_front(make_block, monkeypatch, takes_views):
    """ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE: at TP1, experts that forbid the
    side stream (MegaMoE) take the merged front through the same opaque op:
    three GEMMs instead of five, the same outputs, no stream forked."""
    monkeypatch.setenv("ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE", "1")
    block = make_block(tp=1)
    block.load()
    moe = block.moe
    moe.experts.takes_views = takes_views
    assert moe._front_via_op and not moe._use_dual_stream
    monkeypatch.setattr(moe, "_dual_stream_split", None)
    x = torch.randint(-2, 3, (8, 16)).bfloat16()
    block.gemms.clear()
    actual = moe.traced_forward(x)
    assert sum(w is moe.front_proj.merged_weight for w in block.gemms) == 1
    assert len(block.gemms) == 3
    assert block.seen["routed_input"].is_contiguous() is not takes_views
    moe.front_proj.merged_weight = None
    block.gemms.clear()
    want = moe.traced_forward(x)
    assert len(block.gemms) == 5
    for got, expected in zip(actual, want):
        torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_single_stream_front_merge_is_tp1_only(make_block, monkeypatch):
    monkeypatch.setenv("ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE", "1")
    assert not make_block(tp=2).moe._front_via_op
    monkeypatch.delenv("ATOM_KIMI_K3_SINGLE_STREAM_FRONT_MERGE")
    assert not make_block(tp=1).moe._front_via_op
