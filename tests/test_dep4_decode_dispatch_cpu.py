# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU contracts for FlashDep4MoE pre-routed MoE and shared-expert dispatch."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import Mock, NonCallableMock

import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture(scope="module")
def flash_dep4():
    with atom_under_stubs() as load:
        yield load("atom.models.deepseek_v41.flash_dep4")


@pytest.fixture
def layer(flash_dep4, monkeypatch):
    from atom.model_ops.fused_moe.mori_v2_prepare_finalize import MoriV2ModularKernel

    layer = flash_dep4.FlashDep4MoE.__new__(flash_dep4.FlashDep4MoE)
    torch.nn.Module.__init__(layer)
    layer.prefix = "ffn"
    layer.alt_stream = Mock()
    layer.experts = Mock()
    layer.experts.combine_accepts_shared.return_value = True
    layer.experts.quant_method.use_triton_ep = False
    layer.experts.quant_method.fused_experts = MoriV2ModularKernel(
        NS(mega=NS(accepts_shared_producer=True))
    )
    layer._try_rtk_routes = Mock(return_value=None)
    layer.router_logits = Mock()
    shared_spy = Mock(return_value=NonCallableMock())
    layer._shared_spy = shared_spy
    layer.combine_outputs = Mock()
    monkeypatch.setattr(flash_dep4, "run_shared_expert", shared_spy)
    monkeypatch.setattr(flash_dep4, "v41_record_tbo_expert_output", Mock())
    return layer


@pytest.fixture
def streams(flash_dep4, layer, monkeypatch):
    main, event = Mock(), Mock()
    order = []

    @contextmanager
    def side_stream(stream):
        assert stream is layer.alt_stream
        order.append("enter")
        yield
        order.append("exit")

    layer.alt_stream.wait_stream.side_effect = lambda _: order.append("fork")
    main.wait_stream.side_effect = lambda _: order.append("join")

    def run_shared(owner, *args):
        assert owner is layer
        order.append("shared")
        return layer._shared_spy.return_value

    layer._shared_spy.side_effect = run_shared
    event.record.side_effect = lambda _: order.append("record")
    shared = layer._shared_spy.return_value
    shared.record_stream.side_effect = lambda _: order.append("retain")
    cuda = NS(
        current_stream=Mock(return_value=main),
        stream=side_stream,
        Event=Mock(return_value=event),
    )
    monkeypatch.setattr(
        flash_dep4, "torch", NS(cuda=cuda, compiler=NS(is_compiling=lambda: False))
    )
    return NS(main=main, event=event, cuda=cuda, order=order, shared=shared)


@pytest.fixture
def inputs():
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    weights = torch.tensor([[0.25, 0.75], [0.625, 0.375]])
    ids = torch.tensor([[3, 1], [0, 2]], dtype=torch.int32)
    return x, weights, ids


@pytest.mark.parametrize(
    "case",
    [
        "decode",
        "token",
        "compiling",
        "eager",
        "draft",
        "prefill",
        "mixed",
        "no_routes",
        "internal_routes",
        "untracked",
        "unphased",
        "prefill_token",
        "replay",
        "missing_context",
        "legacy_mega",
        "unbound_mega",
        "non_mori_v2",
        "triton_ep",
    ],
)
def test_deferred_shared_requires_target_decode(
    flash_dep4, monkeypatch, layer, streams, inputs, case
):
    ctx = NS(
        is_draft=case == "draft",
        is_prefill=case == "prefill",
        forward_mode=NS(
            sync=NS(any_rank_has_prefill=case == "mixed"),
            prefill_token_graph=case == "prefill_token",
        ),
    )
    recording = case in ("token", "prefill_token")
    fc = NS(
        context=None if case == "missing_context" else ctx,
        in_hipgraph=case != "untracked",
        tr_graph="record" if recording else "replay" if case == "replay" else None,
    )
    monkeypatch.setattr(flash_dep4, "get_forward_context", lambda: fc)
    monkeypatch.setattr(
        flash_dep4,
        "_recorder",
        lambda: object() if recording or case == "unphased" else None,
    )
    streams.cuda.is_current_stream_capturing = lambda: case != "eager"
    flash_dep4.torch.compiler.is_compiling = lambda: case == "compiling"
    if case == "legacy_mega":
        layer.experts.quant_method.fused_experts.prepare_finalize.mega = NS(
            accepts_shared_producer=False
        )
    elif case == "unbound_mega":
        layer.experts.quant_method.fused_experts.prepare_finalize.mega = None
    elif case == "non_mori_v2":
        layer.experts.quant_method.fused_experts = NS(prepare_finalize=NS())
    elif case == "triton_ep":
        layer.experts.quant_method.use_triton_ep = True
    x, weights, ids = inputs
    fp8, scale = object(), object()
    deferred = case in ("decode", "token")
    routed = object()

    def consume(hidden, tw, ti, *, shared_add, shared_ready, placed):
        assert hidden is x and tw is weights and ti is ids and placed is False
        assert callable(shared_add) is deferred
        if deferred:
            layer._shared_spy.assert_not_called()
            streams.cuda.Event.assert_not_called()
            assert shared_ready is None
            shared_add, shared_ready = shared_add()
        assert shared_add is streams.shared and shared_ready is streams.event
        shared_ready.record.assert_called_once_with(layer.alt_stream)
        return routed

    layer.experts.expert_pass.side_effect = consume
    if case in ("no_routes", "internal_routes"):
        if case == "internal_routes":
            layer._try_rtk_routes.return_value = (weights, ids)
        layer.routed_expert_forward = Mock(return_value=(routed, False))
        result = layer._dual_stream_with_shared_mxfp8(x, fp8, scale)
        layer._try_rtk_routes.assert_called_once_with(x)
    else:
        result = layer.forward_pre_routed(
            x, weights, ids, x_fp8=fp8, x_scale=scale, dual=True
        )
        layer._try_rtk_routes.assert_not_called()
    if case == "no_routes":
        layer.router_logits.assert_called_once_with(x)
        layer.routed_expert_forward.assert_called_once_with(
            x,
            shared_partial=streams.shared,
            shared_ready=streams.event,
            router_logits=layer.router_logits.return_value,
        )
    else:
        flash_dep4.v41_record_tbo_expert_output.assert_called_once_with(routed)
    layer._shared_spy.assert_called_once_with(layer, x, fp8, scale)
    streams.cuda.current_stream.assert_called_once_with(x.device)
    layer.alt_stream.wait_stream.assert_called_once_with(streams.main)
    streams.cuda.Event.assert_called_once_with()
    streams.event.record.assert_called_once_with(layer.alt_stream)
    streams.shared.record_stream.assert_called_once_with(streams.main)
    assert streams.order == ["fork", "enter", "shared", "record", "exit", "retain"]
    layer.combine_outputs.assert_called_once_with(
        routed, None, prefix="ffn.combine_outputs"
    )
    assert result is layer.combine_outputs.return_value


@pytest.mark.parametrize("dual,accepts", [(False, True), (False, False), (True, False)])
def test_forward_pre_routed_separate_shared(
    flash_dep4, layer, streams, inputs, dual, accepts
):
    x, weights, ids = inputs
    fp8, scale = object(), object()
    layer.experts.combine_accepts_shared.return_value = accepts
    result = layer.forward_pre_routed(
        x, weights, ids, x_fp8=fp8, x_scale=scale, dual=dual
    )
    layer.router_logits.assert_not_called()
    layer._try_rtk_routes.assert_not_called()
    layer._shared_spy.assert_called_once_with(layer, x, fp8, scale)
    layer.experts.expert_pass.assert_called_once_with(x, weights, ids, placed=False)
    routed = layer.experts.expert_pass.return_value
    flash_dep4.v41_record_tbo_expert_output.assert_called_once_with(routed)
    streams.cuda.Event.assert_not_called()
    if dual:
        assert streams.order == ["fork", "enter", "shared", "exit", "retain", "join"]
    else:
        assert streams.order == ["shared"]
    layer.combine_outputs.assert_called_once_with(
        routed, streams.shared, prefix="ffn.combine_outputs"
    )
    assert result is layer.combine_outputs.return_value


@pytest.mark.parametrize("capturing", [False, True])
def test_forward_pre_routed_without_shared(
    flash_dep4, monkeypatch, layer, streams, inputs, capturing
):
    streams.cuda.is_current_stream_capturing = lambda: capturing
    fc = NS(
        in_hipgraph=True,
        tr_graph=None,
        context=NS(is_prefill=False, is_draft=False, forward_mode=None),
    )
    monkeypatch.setattr(flash_dep4, "get_forward_context", lambda: fc)
    layer._shared_spy.return_value = None
    monkeypatch.setattr(flash_dep4, "_dual_stream_is_active", Mock(return_value=True))

    routed = object()

    def consume(x, weights, ids, *, shared_add, shared_ready, placed):
        assert placed is False and shared_ready is None
        if capturing:
            layer._shared_spy.assert_not_called()
            assert shared_add() == (None, None)
        else:
            assert shared_add is None
        return routed

    layer.experts.expert_pass.side_effect = consume
    result = layer.forward_pre_routed(*inputs)
    flash_dep4._dual_stream_is_active.assert_called_once_with(layer, inputs[0].shape[0])
    layer.experts.expert_pass.assert_called_once()
    layer._shared_spy.assert_called_once_with(layer, inputs[0], None, None)
    assert result is layer.combine_outputs.return_value


@pytest.mark.parametrize("row,slot", [(0, 0), (0, 1), (1, 0), (1, 1)])
def test_forward_pre_routed_per_route_placement(layer, inputs, monkeypatch, row, slot):
    from atom.model_ops import moe as fused

    x, weights, ids = inputs
    method = Mock()
    method.place_experts.side_effect = lambda owner, tw, ti, gathered: (
        tw,
        (ti + 1) % 4,
    )
    method.apply.side_effect = lambda **kw: kw["topk_weights"] * (kw["topk_ids"] + 1)
    experts = NS(
        quant_method=method,
        moe_parallel_config=NS(pcp_merge=False),
        global_num_experts=4,
        expert_map=None,
        activation="silu",
        apply_router_weight_on_input=False,
        prefix="ffn.experts",
    )
    experts.expert_pass = Mock(wraps=partial(fused.FusedMoE._run_experts, experts))
    layer.experts = experts
    monkeypatch.setattr(fused, "get_forward_context", lambda: NS(context=NS()))
    monkeypatch.setattr(fused, "pass_scheduled_tokens_gpu", lambda rows: None)
    layer._shared_spy.return_value = None
    layer.tp_size = 1
    del layer.combine_outputs
    baseline = layer.forward_pre_routed(x, weights, ids, dual=False)
    torch.testing.assert_close(baseline, torch.tensor([[0.25, 2.25], [1.25, 1.5]]))
    changed = weights.clone()
    changed[row, slot] = 0
    output = layer.forward_pre_routed(x, changed, ids, dual=False)
    expected = baseline.clone()
    expected[row, slot] = 0
    torch.testing.assert_close(output, expected)
    changed_ids = ids.clone()
    changed_ids[row, slot] = (ids[row, slot] + 1) % 4
    output = layer.forward_pre_routed(x, weights, changed_ids, dual=False)
    expected[row, slot] = weights[row, slot] * [2, 3, 4, 1][changed_ids[row, slot]]
    torch.testing.assert_close(output, expected)
    assert method.place_experts.call_count == experts.expert_pass.call_count == 3


@pytest.mark.parametrize("failure", [False, True])
def test_dual_separate_always_joins_side_stream(layer, streams, inputs, failure):
    layer.experts.combine_accepts_shared.return_value = False
    if failure:
        layer._shared_spy.side_effect = RuntimeError("shared failed")
        with pytest.raises(RuntimeError, match="shared failed"):
            layer.forward_pre_routed(*inputs, dual=True)
        layer.combine_outputs.assert_not_called()
    else:
        layer._shared_spy.return_value = None
        layer.forward_pre_routed(*inputs, dual=True)
    streams.main.wait_stream.assert_called_once_with(layer.alt_stream)


@pytest.mark.parametrize(
    "cls_name",
    [
        "FlashDep4MoE",
        "FlashDep4DraftMoE",
        "FlashTp4DraftMoE",
        "FlashTp4MoE",
    ],
)
def test_all_flash_moe_classes_dual_stream_fallback_calls_real_v4_moe(
    monkeypatch, cls_name
):
    """Ineligible dual_stream_moe_forward delegates to V4MoE.dual_stream_moe_forward(self, x)."""
    with atom_under_stubs() as load, monkeypatch.context() as mp:
        flash_dep4 = load("atom.models.deepseek_v41.flash_dep4")
        flash_tp4 = load("atom.models.deepseek_v41.flash_tp4")
        flash_common = load("atom.models.deepseek_v41.flash_common")
        v4_mod = load("atom.models.deepseek_v4")

        cls = getattr(flash_dep4, cls_name, None) or getattr(flash_tp4, cls_name)
        mod = cls.__new__(cls)
        torch.nn.Module.__init__(mod)
        mod.prefix = "layers.0.ffn"
        mod._use_comm_fused_dispatch = False
        mod.alt_stream = Mock()
        mod.experts = NS(combine_accepts_shared=lambda n: True)
        mod.router_logits = lambda x: "rlogits"
        shared_tensor = Mock()
        mod.shared_experts = NS(forward=lambda x: shared_tensor)
        mod._routed_with_shared_in_combine = lambda x, sh, ev, *, router_logits: (
            "v4_fallback_ok",
            router_logits,
        )
        if hasattr(cls, "decode_mono_eligible"):
            mod.decode_mono_eligible = lambda: False

        @contextmanager
        def fake_stream(s):
            yield

        mp.setattr(v4_mod.torch.cuda, "current_stream", lambda dev=None: Mock())
        mp.setattr(v4_mod.torch.cuda, "stream", fake_stream)
        mp.setattr(v4_mod.torch.cuda, "Event", lambda: Mock())
        mp.setattr(flash_common, "try_draft_rtk_routes", lambda layer, x: None)
        mp.setattr(flash_tp4.c16_phase2, "active", lambda: False, raising=False)

        x = torch.zeros((8, 16), dtype=torch.bfloat16)
        assert mod.dual_stream_moe_forward(x) == ("v4_fallback_ok", "rlogits")


@pytest.mark.parametrize("accepts_producer", [False, True])
def test_native_mori_capture_handoff(
    flash_dep4, layer, streams, inputs, monkeypatch, accepts_producer
):
    from atom.model_ops.fused_moe.mori_v2_prepare_finalize import MoriV2ModularKernel

    class Mega:
        accepts_shared_producer = accepts_producer
        max_tokens_per_rank = 8

        def __call__(self, x, weights, ids, *, shared_add, shared_ready, **kwargs):
            streams.order.append("dispatch")
            assert callable(shared_add) is accepts_producer
            if accepts_producer:
                assert shared_ready is None
                shared_add, shared_ready = shared_add()
            assert shared_add is streams.shared and shared_ready is streams.event
            shared_ready.record.assert_called_once_with(layer.alt_stream)
            streams.order.append("wait")
            return x

    prepare = NS(
        mega=Mega(), num_dispatchers=lambda: 4, combine_wire_for_step=lambda: "bf16"
    )
    kernel = MoriV2ModularKernel(prepare)
    kernel._assert_recipe_matches = Mock()
    kernel._recv_bound = Mock(return_value=None)
    layer.experts.quant_method.fused_experts = kernel
    monkeypatch.setattr(flash_dep4, "_target_decode_capturing", lambda: True)

    def expert_pass(x, weights, ids, *, placed, **kwargs):
        assert placed is False
        return kernel.forward(x, None, None, weights, ids, **kwargs)

    layer.experts.expert_pass.side_effect = expert_pass
    layer.forward_pre_routed(*inputs, dual=True)
    order = streams.order
    assert (order.index("dispatch") < order.index("shared")) is accepts_producer
    assert order.index("shared") < order.index("record") < order.index("wait")
