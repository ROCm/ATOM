# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU checks of SP MegaMoE dispatch, tiling and setup agreement."""

import sys
from functools import partial
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from conftest import require_gpu_stack

from atom.model_ops.fused_moe import sp_mega_moe as fusion
from atom.model_ops.fused_moe.sp_mega_moe import SPMegaMoE, TPMegaMoE, local_token_tile


class _Layer(SimpleNamespace):
    # Keyed by identity, as the FusedMoE modules are (`tp_shared_experts`).
    __hash__ = object.__hash__
    __eq__ = object.__eq__


def _layer(moe):
    method = object.__new__(moe.Mxfp4MoEMethod)
    method.quant_type = moe.QuantType.per_1x32
    method.fp8_activations = False
    return _Layer(
        quant_method=method,
        expert_layout=SimpleNamespace(
            shared_is_routed=False, uses_dispatch_remap=False
        ),
        hidden_size=6144,
        intermediate_size_per_partition=768,
        local_num_experts=129,
        top_k=4,
        num_fused_shared_experts=1,
        activation=moe.ActivationType.Swiglu,
        apply_router_weight_on_input=False,
        reduce_results=False,
        prefix="experts",
    )


def test_small_decode_batches_keep_the_native_moe():
    """AITER's own resolver: at SP4, M3's MXFP4 SwiGLU MoE quantizes to FP4,
    so MegaMoE runs, from 256 global tokens, 64 rows a rank. First in the
    module, so that on a GPU host it imports the real MoE before any stub."""
    resolver = require_gpu_stack("aiter.fused_moe")
    if not hasattr(resolver, "resolve_activation_dtype"):
        pytest.skip("AITER without resolve_activation_dtype")
    from atom.model_ops import moe

    layer = _layer(moe)
    layer.quant_method.is_guinterleave = False
    layer.w13_weight = torch.empty(1, dtype=moe.dtypes.fp4x2)
    runtime = SimpleNamespace(cfg=SimpleNamespace(world_size=4))
    backend = SPMegaMoE(runtime, layer, 1, None)
    assert [backend.runs(r) for r in (1, 63, 64, 8192)] == [False, False, True, True]


@pytest.mark.parametrize("use_mega", [False, True])
def test_mega_moe_runs_where_aiter_picks_fp4_activations(
    monkeypatch, sp_modules, use_mega
):
    """AITER's resolver decides, asked about the padded global batch exactly
    as the native MoE would ask it."""
    from importlib import import_module

    moe = sp_modules.moe
    layer = _layer(moe)
    layer.quant_method.is_guinterleave = False
    layer.w13_weight = torch.empty(1, dtype=moe.dtypes.fp4x2)
    resolver = Mock(return_value=moe.dtypes.fp4x2 if use_mega else torch.bfloat16)
    monkeypatch.setattr(
        import_module("aiter.fused_moe"),
        "resolve_activation_dtype",
        resolver,
        raising=False,
    )
    runtime = SimpleNamespace(cfg=SimpleNamespace(world_size=4), forward=Mock())
    backend = SPMegaMoE(runtime, layer, 1, None)
    rows = 64
    assert backend.runs(rows) is use_mega
    resolver.assert_called_once_with(
        moe.QuantType.per_1x32,
        moe.dtypes.fp4x2,
        activation=moe.ActivationType.Swiglu,
        gate_mode=moe.GateMode.SEPARATED,
        M=rows * 4,
        gate_up_interleave=None,
    )
    if not use_mega:
        return
    layer.sp_mega_moe = SimpleNamespace(runs=backend.runs, forward=Mock())
    x, logits = torch.ones(rows, 8), torch.zeros(rows, 128)
    out = moe.FusedMoE.forward_impl(layer, x, logits)
    assert out is layer.sp_mega_moe.forward.return_value
    layer.sp_mega_moe.forward.assert_called_once_with(layer, x, logits)


@pytest.mark.parametrize(
    ("budget", "world_size", "tile"),
    [(2048, 4, 512), (4098, 4, 1025), (65536, 4, 8192), (16385, 8, 2049)],
)
def test_tile_covers_the_largest_local_shard(budget, world_size, tile):
    assert local_token_tile(budget, world_size) == tile


@pytest.mark.parametrize("rows", [8, 65])
def test_large_batches_run_in_local_tiles_into_a_fresh_output(rows):
    launches = []

    def launch(hidden, weights, ids, *, out):
        # Every tile keeps its own rows' routing.
        torch.testing.assert_close(ids[:, :1].bfloat16(), hidden[:, :1])
        launches.append(hidden.shape[0])
        out.copy_(hidden * 2)

    runtime = SimpleNamespace(max_local_tokens=32, set_weights=Mock(), forward=launch)
    backend = SPMegaMoE(runtime, None, 1, None)
    backend.runs = lambda rows: True
    backend._route = lambda layer, hidden, logits: (
        torch.ones(hidden.shape[0], 5),
        hidden[:, :1].int().expand(-1, 5),
    )
    layer = SimpleNamespace(
        w13_weight=object(),
        w13_weight_scale=object(),
        w2_weight=object(),
        w2_weight_scale=object(),
    )
    x = (torch.arange(rows) % 8).bfloat16()[:, None].expand(rows, 8).contiguous()
    before = x.clone()
    out = backend.forward(layer, x, torch.empty(rows, 128))
    torch.testing.assert_close(out, before * 2)
    torch.testing.assert_close(x, before)
    assert launches == ([32, 32, 1] if rows == 65 else [8])
    runtime.set_weights.assert_called_once_with(
        w1=layer.w13_weight,
        w1_scale=layer.w13_weight_scale,
        w2=layer.w2_weight,
        w2_scale=layer.w2_weight_scale,
    )


def _servable_layer(moe):
    layer = _layer(moe)
    method = layer.quant_method
    vars(method).update(
        quant_dtype=moe.dtypes.fp4x2,
        is_guinterleave=False,
        use_triton=False,
        use_triton_decode=False,
        use_triton_ep=False,
        fused_experts=None,
        hidden_pad=0,
        intermediate_pad=0,
    )
    hidden, inter, experts = 256, 128, 5
    vars(layer).update(
        hidden_size=hidden,
        intermediate_size_per_partition=inter,
        local_num_experts=experts,
        w13_bias=None,
        w2_bias=None,
        w13_input_scale=None,
        w2_input_scale=None,
    )
    for name, shape in (
        ("w13_weight", (experts, 2 * inter, hidden // 2)),
        ("w2_weight", (experts, hidden, inter // 2)),
        ("w13_weight_scale", (experts * 2 * inter, hidden // 32)),
        ("w2_weight_scale", (experts * hidden, inter // 32)),
    ):
        value = torch.empty(shape, dtype=torch.uint8)
        value.is_shuffled = True
        setattr(layer, name, value)
    layer.sp_mega_moe = None
    return layer


def _pcp_group(monkeypatch, group):
    parallel_state = ModuleType("aiter.dist.parallel_state")
    parallel_state.get_pcp_group = parallel_state.get_tp_group = lambda: group
    monkeypatch.setitem(sys.modules, parallel_state.__name__, parallel_state)


def _model(layer, shared=None):
    """A model of one FusedMoE `layer`; with ``shared``, the TP MoE block that
    owns it and its MXFP8 shared expert too."""
    modules = [torch.nn.Identity(), layer]
    if shared is not None:
        modules.append(SimpleNamespace(experts=layer, tp_mega_shared=shared))
    return SimpleNamespace(modules=lambda: modules)


def _config(backend="mega", mnbt=1024, tp=False):
    return SimpleNamespace(
        moe_backend=backend,
        sequence_parallel_size=1 if tp else 4,
        enable_expert_parallel=False,
        max_num_batched_tokens=mnbt,
    )


@pytest.mark.parametrize("backend", ["standard", "mega"])
def test_only_the_mega_backend_runs_it_and_refuses_ineligible_layers(
    monkeypatch, sp_modules, backend
):
    layer = _servable_layer(sp_modules.moe)
    assert fusion._unsupported_layer(layer) is None
    layer.w2_weight = layer.w2_weight.view(5, 128, 128)
    assert "w2_weight" in fusion._unsupported_layer(layer)

    _pcp_group(monkeypatch, SimpleNamespace(cpu_group=None))
    monkeypatch.setattr(fusion, "_unsupported_config", lambda config: None)
    initialize = partial(fusion.initialize_sp_mega_moe, _model(layer), _config(backend))
    if backend == "standard":
        assert initialize() is None
        return
    with pytest.raises(RuntimeError, match="experts: w2_weight"):
        initialize()


def _initialize(monkeypatch, sp_modules, runtime, mnbt=1024, tp=False, shared=None):
    layer = _servable_layer(sp_modules.moe)
    mega = ModuleType("aiter.ops.flydsl.mega_moe_tp")
    mega.MegaMoeTPConfig = dict
    mega.MegaMoeTP = runtime
    mega.mega_moe_tp_supported = lambda: True
    monkeypatch.setitem(sys.modules, mega.__name__, mega)
    _pcp_group(
        monkeypatch, SimpleNamespace(world_size=4, rank_in_group=0, cpu_group=None)
    )
    monkeypatch.setattr(fusion, "_unsupported_config", lambda config: None)
    return layer, partial(
        fusion.initialize_sp_mega_moe,
        _model(layer, shared),
        _config(mnbt=mnbt, tp=tp),
    )


class _AiterError(RuntimeError):
    """Whatever AITER raises during setup."""


@pytest.mark.parametrize("tp", [False, True])
def test_a_setup_error_propagates_unchanged_without_a_collective_close(
    monkeypatch, sp_modules, tp
):
    """AITER's own exception reaches the caller as raised (same object, no
    wrapping). The half-built runtime is not closed: close() is collective,
    and a rank whose warmup failed alone would wait in it while its peers are
    still in prepare's collectives; startup exits and teardown frees it."""
    error = _AiterError("MegaMoeTP.prepare: warmup launches timed out")
    runtime = Mock(max_local_tokens=256, bigm_m=0)
    runtime.prepare_all.side_effect = runtime.prepare.side_effect = error
    factory = Mock(return_value=runtime)
    layer, initialize = _initialize(
        monkeypatch, sp_modules, factory, tp=tp, shared={"w1_shared": 5}
    )
    if tp:
        vars(layer).update(vars(_tp_servable_layer(sp_modules.moe)))
    with pytest.raises(_AiterError) as raised:
        initialize()
    assert raised.value is error
    assert factory.call_args.args[0]["max_local_tokens"] == 256
    runtime.close.assert_not_called()
    assert layer.sp_mega_moe is None


def test_a_construction_error_propagates_unchanged(monkeypatch, sp_modules):
    error = _AiterError("MegaMoeTP: no IPC")
    _, initialize = _initialize(monkeypatch, sp_modules, Mock(side_effect=error))
    with pytest.raises(_AiterError) as raised:
        initialize()
    assert raised.value is error


def test_epoch_count_covers_every_tile_of_the_largest_shard(monkeypatch, sp_modules):
    # 65536 tokens over SP4 are 16384 local rows: eight 2048-row launches.
    runtime = Mock(
        return_value=Mock(
            max_local_tokens=2048, bigm_m=0, **{"poll_errors.return_value": 0}
        )
    )
    layer, initialize = _initialize(monkeypatch, sp_modules, runtime, mnbt=65536)
    backend = initialize()
    assert runtime.call_args.args[0]["max_local_tokens"] == 8192
    runtime.return_value.prepare_all.assert_called_once_with()
    assert layer.sp_mega_moe is backend
    backend.runs = lambda rows: True
    backend.before_step(16384)
    assert backend.launches == 8


def test_warmup_timeout_on_any_rank_closes_the_runtime_and_raises(
    monkeypatch, sp_modules
):
    # The big-M warmup raises nothing: a timed-out wait is only in the bits.
    runtime = Mock(max_local_tokens=256, bigm_m=0, **{"poll_errors.return_value": 0})
    layer, initialize = _initialize(monkeypatch, sp_modules, Mock(return_value=runtime))
    monkeypatch.setattr(fusion, "group_max", lambda bits, group: max(bits, 32))
    with pytest.raises(RuntimeError, match="warmup wait timed out"):
        initialize()
    runtime.close.assert_called_once_with()
    assert layer.sp_mega_moe is None


@pytest.fixture
def host_copies(monkeypatch):
    # The timeout bits are copied to pinned memory behind an event.
    monkeypatch.setattr(torch.Tensor, "pin_memory", lambda self: self)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=Mock(), query=lambda: True)
    )


def _counted(runtime, layers=1):
    backend = SPMegaMoE(runtime, None, layers, None)
    # Single-row steps are decode, which keeps the native MoE.
    backend.runs = lambda rows: rows > 1
    return backend


def test_only_megamoe_steps_are_counted(monkeypatch, host_copies):
    monkeypatch.setattr(fusion, "RESET_LAUNCHES", 8)
    error_flag = Mock(return_value=torch.zeros(1, dtype=torch.int32))
    runtime = SimpleNamespace(
        reset=Mock(), error_flag=error_flag, poll_errors=lambda: 0, max_local_tokens=16
    )
    backend = _counted(runtime, layers=3)
    for rows in (1, 16, 1, 1, 1):
        backend.before_step(rows)
    assert backend.launches == 3
    # One host copy covers the MegaMoE step; decode adds none.
    assert error_flag.call_count == 1
    backend.before_step(32)
    runtime.reset.assert_called_once_with()
    assert backend.launches == 0


def test_timed_out_launch_fails_a_later_step_and_skips_the_close(host_copies):
    # The step's output is already invalid; later steps must not run on.
    flag = torch.zeros(1, dtype=torch.int32)
    runtime = SimpleNamespace(
        error_flag=lambda: flag, cfg=Mock(rank=2), max_local_tokens=16, close=Mock()
    )
    backend = _counted(runtime)
    backend.before_step(16)
    flag[0] = 4  # a wait in this step timed out
    backend.before_step(1)
    with pytest.raises(RuntimeError, match="rank 2: a MegaMoeTP wait timed out"):
        backend.before_step(1)
    # Peers still in the step would never reach the collective close().
    backend.close()
    runtime.close.assert_not_called()
    _counted(runtime).close()
    runtime.close.assert_called_once_with()


@pytest.mark.parametrize("local,peer", [(4, 0), (0, 4)])
def test_epoch_reset_first_fails_on_any_rank_timeout(
    monkeypatch, host_copies, local, peer
):
    # reset() clears the bits, which the async copy may not have read yet.
    monkeypatch.setattr(fusion, "RESET_LAUNCHES", 1)
    monkeypatch.setattr(
        torch.cuda, "Event", lambda: SimpleNamespace(record=Mock(), query=lambda: False)
    )
    monkeypatch.setattr(fusion, "group_max", lambda bits, group: max(bits, peer))
    runtime = SimpleNamespace(
        error_flag=lambda: torch.zeros(1, dtype=torch.int32),
        poll_errors=lambda: local,
        reset=Mock(),
        cfg=Mock(rank=2),
        max_local_tokens=16,
    )
    backend = _counted(runtime)
    with pytest.raises(RuntimeError, match="rank 2: a MegaMoeTP wait timed out"):
        backend.before_step(16)
    runtime.reset.assert_not_called()


def _warmed(monkeypatch, bits_by_rank):
    """A backend whose startup warmup forward left ``bits_by_rank`` (this rank
    first, then its peers), agreed through a stand-in ``group_max``."""
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    state = {"bits": bits_by_rank}

    def reset():  # AITER's reset() zeroes the sticky bits on every rank
        state["bits"] = [0] * len(bits_by_rank)

    monkeypatch.setattr(
        fusion, "group_max", lambda bits, group: max([bits, *state["bits"][1:]])
    )
    runtime = SimpleNamespace(
        poll_errors=lambda: state["bits"][0],
        reset=Mock(side_effect=reset),
        cfg=Mock(rank=1),
        max_local_tokens=16,
    )
    backend = _counted(runtime)
    # A copy of the bits enqueued by the warmup step's before_step.
    backend._copy_pending = backend._uncopied = True
    backend.launches = 5
    return backend, runtime


@pytest.mark.parametrize("bits", [[0, 4], [4, 0]])
def test_a_warmup_timeout_on_any_rank_resets_every_rank_and_serving_continues(
    monkeypatch, bits, caplog
):
    # One rank's first-forward JIT lags its peers past AITER's wait timeout:
    # agreed and reset after warmup_model, not raised at the first request.
    backend, runtime = _warmed(monkeypatch, bits)
    with caplog.at_level("WARNING"):
        backend.after_warmup()
    runtime.reset.assert_called_once_with()
    assert backend.launches == 0 and not backend.failed
    # The stale copy of the pre-reset bits is dropped, not read later.
    assert not backend._copy_pending and not backend._uncopied
    assert "during the startup warmup forward" in caplog.text
    # One agreement, no poll after the reset (it zeroes the bits).
    assert runtime.reset.call_count == 1


def test_a_clean_warmup_resets_nothing(monkeypatch):
    backend, runtime = _warmed(monkeypatch, [0, 0])
    backend.after_warmup()
    runtime.reset.assert_not_called()
    assert backend.launches == 5


def test_tp_steps_poll_the_sp_prefill_runtime_for_a_timeout(host_copies):
    # A timed-out SP prefill launch must fail later TP-only steps (decode,
    # native-TBO prefill) too, which never call the SP backend's before_step.
    backend = _tp_backend(
        _tp_runtime(
            error_flag=lambda: torch.zeros(1, dtype=torch.int32), poll_errors=lambda: 0
        )
    )
    flag = torch.zeros(1, dtype=torch.int32)
    sp = SPMegaMoE(
        SimpleNamespace(error_flag=lambda: flag, cfg=Mock(rank=3), max_local_tokens=16),
        None,
        1,
        None,
    )
    sp.runs = lambda rows: True
    backend.sp = sp
    sp.before_step(16)  # an SP prefill step launched
    flag[0] = 4  # ... and one of its waits timed out
    backend.before_step(1)  # TP decode: copies the SP bits
    with pytest.raises(RuntimeError, match="rank 3: a MegaMoeTP wait timed out"):
        backend.before_step(1)
    assert sp.launches == 1  # polled, not counted


def test_tp_after_warmup_covers_the_sp_prefill_runtime(monkeypatch):
    backend = _tp_backend(_tp_runtime())
    calls = []
    monkeypatch.setattr(
        SPMegaMoE, "after_warmup", lambda self, stage: calls.append((self, stage))
    )
    backend.sp = SimpleNamespace(after_warmup=lambda stage: calls.append(("sp", stage)))
    backend.after_warmup("capture")
    assert calls == [(backend, "capture"), ("sp", "capture")]


# -- pure TP (TPMegaMoE) --------------------------------------------------------


@pytest.mark.parametrize(
    ("override", "selected"),
    [
        ({}, True),
        ({"moe_backend": "standard"}, False),
        ({"enable_expert_parallel": True}, False),  # MoRI MegaMoE
        ({"sequence_parallel_size": 4}, False),
    ],
)
def test_mega_backend_selects_the_tp_mode_on_pure_tp_only(override, selected):
    config = _config(tp=True)
    vars(config).update(override)
    assert fusion.tp_mega_moe_selected(config) is selected


@pytest.mark.parametrize("ep", [False, True])
def test_mega_selects_the_ep_method_only_under_ep(monkeypatch, sp_modules, ep):
    """`mega` without EP (SP / TP MegaMoE) runs over the standard MXFP4
    method's weights, and does not hold the layer to the EP method."""
    moe = sp_modules.moe
    monkeypatch.setattr(
        moe,
        "get_current_atom_config",
        lambda: SimpleNamespace(moe_backend="mega", enable_expert_parallel=ep),
    )
    want = moe.MegaMxfp4MoEMethod if ep else moe.Mxfp4MoEMethod
    assert moe._mxfp4_moe_method_cls() is want


def _tp_servable_layer(moe):
    layer = _servable_layer(moe)
    vars(layer).update(
        local_num_experts=4,
        num_fused_shared_experts=0,
        scoring_func="sigmoid",
        use_grouped_topk=False,
        custom_routing_function=None,
    )
    for name, shape in (
        ("w13_weight", (4, 256, 128)),
        ("w2_weight", (4, 256, 64)),
        ("w13_weight_scale", (4 * 256, 8)),
        ("w2_weight_scale", (4 * 256, 4)),
    ):
        value = torch.empty(shape, dtype=torch.uint8)
        value.is_shuffled = True
        setattr(layer, name, value)
    return layer


def test_tp_needs_the_mxfp8_shared_expert_kept_apart_and_unreduced(sp_modules):
    layer = _tp_servable_layer(sp_modules.moe)
    check = partial(fusion._unsupported_layer, layer, True, {"w1_shared": 5})
    assert check() is None
    # SP serves the fused shared expert only.
    assert "fused shared expert" in fusion._unsupported_layer(layer)
    layer.num_fused_shared_experts = 1
    assert "kept apart" in check()
    layer.num_fused_shared_experts = 0
    # The MoE block all-reduces a step the kernel does not take; a reducing
    # FusedMoE would reduce it twice.
    layer.reduce_results = True
    assert "needs unreduced" in check()
    layer.reduce_results = False
    # The block hands its shared expert over explicitly.
    assert "tp_mega_shared" in fusion._unsupported_layer(layer, tp=True)
    layer.scoring_func = "softmax"
    assert "sigmoid" in check()


def _tp_runtime(max_local=16, bigm_m=0, **attrs):
    return SimpleNamespace(
        max_local_tokens=max_local,
        bigm_m=bigm_m,
        cfg=SimpleNamespace(world_size=4, rank=0),
        **attrs,
    )


def _tp_layer(**attrs):
    """The expert fields TPMegaMoE reads (its route scratch: top_k, the
    shared expert's id, the device)."""
    attrs.setdefault("hidden_size", 8)
    return SimpleNamespace(
        top_k=4, local_num_experts=128, w13_weight=torch.empty(0), **attrs
    )


def _tp_backend(runtime, layers=1):
    return TPMegaMoE(runtime, _tp_layer(), layers, None)


@pytest.mark.parametrize("rows", [8, 1, 3, 13])
def test_tp_forward_is_one_launch_with_the_shared_route_appended(monkeypatch, rows):
    """Routed weights scaled by the routed scale, then the shared expert (the
    last expert, weight 1); the output buffer is the caller's. A row count
    that is not a multiple of tp is padded here, in the persistent buffers:
    zero activations routed to no expert (the shared column untouched), their
    outputs dropped."""
    import aiter

    from atom.utils import forward_context

    launches = []

    def launch(hidden, weights, ids, out=None):
        launches.append((hidden.clone(), weights.clone(), ids.clone()))
        y = hidden * 2
        return y if out is None else out.copy_(y)

    def gating(weights, ids, logits, bias, renormalize, scale, *, score_func, **kw):
        weights.copy_(torch.full_like(weights, 0.25) * scale)
        ids.copy_(torch.arange(weights.shape[1], dtype=torch.int32))

    monkeypatch.setattr(aiter, "topk_gating", gating, raising=False)
    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda r: None)
    runtime = _tp_runtime(set_weights=Mock(), forward=launch)
    backend = _tp_backend(runtime)
    backend._pad_x.fill_(7.0)  # stale rows from an earlier step
    layer = SimpleNamespace(
        w13_weight=1, w13_weight_scale=2, w2_weight=3, w2_weight_scale=4,
        top_k=4, local_num_experts=128, e_score_correction_bias=None,
        renormalize=True, routed_scaling_factor=2.0, scoring_func="sigmoid",
    )  # fmt: skip
    shared = {"w1_shared": 5, "w1_shared_scale": 6, "w2_shared": 7,
              "w2_shared_scale": 8}  # fmt: skip
    x = (torch.arange(rows) + 1).bfloat16()[:, None].expand(rows, 8).contiguous()
    before = x.clone()
    out = backend.forward(layer, x, torch.zeros(rows, 128), shared)
    torch.testing.assert_close(out, before * 2)
    torch.testing.assert_close(x, before)
    runtime.set_weights.assert_called_once_with(
        w1=1, w1_scale=2, w2=3, w2_scale=4,
        w1_shared=5, w1_shared_scale=6, w2_shared=7, w2_shared_scale=8,
    )  # fmt: skip
    ((launched, weights, ids),) = launches
    padded = -(-rows // 4) * 4
    assert launched.shape[0] == padded
    torch.testing.assert_close(launched[:rows], before)
    assert (launched[rows:] == 0).all()
    assert (weights[:rows, :4] == 0.5).all() and (weights[:, 4] == 1.0).all()
    assert (ids[:rows, :4] == torch.arange(4)).all() and (ids[:, 4] == 128).all()
    assert (weights[rows:, :4] == 0).all() and (ids[rows:, :4] == -1).all()


def test_uneven_steps_pad_into_one_persistent_buffer(monkeypatch):
    """Every row count that is not a multiple of tp reaches AITER as the same
    persistent activation and route buffers, sliced: nothing is kept per row
    count (AITER's own padding would keep a copy per count), and big-M steps
    pass through unpadded (AITER splits them itself)."""
    import aiter

    from atom.utils import forward_context

    monkeypatch.setattr(aiter, "topk_gating", Mock(), raising=False)
    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda r: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    seen = []

    def launch(hidden, weights, ids, out=None):
        seen.append((hidden.shape[0], hidden.data_ptr(), weights.data_ptr()))
        y = torch.zeros(hidden.shape[0], 8, dtype=torch.bfloat16)
        return y if out is None else out.copy_(y)

    runtime = _tp_runtime(
        max_local=2048, bigm_m=2048, set_weights=Mock(), forward=launch
    )
    backend = _tp_backend(runtime)
    layer = _tp_layer(
        w13_weight_scale=2, w2_weight=3, w2_weight_scale=4,
        e_score_correction_bias=None, renormalize=True,
        routed_scaling_factor=1.0, scoring_func="sigmoid",
    )  # fmt: skip
    assert backend._pad_x.shape == (8188, 8)
    for rows in range(3073, 3081):
        backend.forward(
            layer, torch.ones(rows, 8, dtype=torch.bfloat16), torch.zeros(rows, 128), {}
        )
    pad, routes = backend._pad_x.data_ptr(), backend._route_scratch[0].data_ptr()
    for rows, (launched, x_ptr, w_ptr) in zip(range(3073, 3081), seen):
        assert launched % 4 == 0 and launched - rows < 4
        assert w_ptr == routes
        assert x_ptr == (pad if rows % 4 else x_ptr)
    # Big-M (from 8189 rows) is handed over as is.
    backend.forward(
        layer, torch.ones(8189, 8, dtype=torch.bfloat16), torch.zeros(8189, 128), {}
    )
    assert seen[-1][0] == 8189 and seen[-1][1] != pad


def test_tp_serves_every_row_count(monkeypatch):
    """No fallback: every step runs MegaMoE; AITER picks its path (the
    coverage log names it)."""
    # 32768 rows a step (8192 local), big-M from 8192 rows (2048 local).
    backend = _tp_backend(_tp_runtime(max_local=8192, bigm_m=2048))
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    assert all(backend.runs(rows) for rows in range(1, 32769))
    capturing[0] = True
    assert all(backend.runs(rows) for rows in (1, 897, 1024, 6145, 8191, 8192))
    # `ar` splits ceil(rows / 4) a rank: big-M from 2048 local rows, 8189.
    assert [backend.tier(r) for r in (1, 1024, 7168, 8188, 8189, 32768)] == [
        "small-batch engine"
    ] * 4 + ["big-M"] * 2
    # No big-M path (AITER without it for the shape, or a small step budget).
    small = _tp_backend(_tp_runtime(max_local=64))
    assert small.bigm_rows == 0 and small.tier(256) == "small-batch engine"


def _tp_forward_backend(monkeypatch, capturing):
    import aiter

    from atom.utils import forward_context

    monkeypatch.setattr(aiter, "topk_gating", Mock(), raising=False)
    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda r: None)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)

    def launch(hidden, weights, ids, out=None):
        y = torch.zeros(hidden.shape[0], hidden.shape[1])
        return y if out is None else out.copy_(y)

    runtime = _tp_runtime(
        max_local=2048,
        bigm_m=2048,
        set_weights=Mock(),
        forward=Mock(side_effect=launch),
    )
    layer = _tp_layer(
        w13_weight_scale=2, w2_weight=3, w2_weight_scale=4,
        e_score_correction_bias=None, renormalize=True,
        routed_scaling_factor=1.0, scoring_func="sigmoid",
    )  # fmt: skip
    return _tp_backend(runtime), layer, runtime


@pytest.mark.parametrize("capturing", [False, True])
def test_a_captured_big_m_step_is_refused(monkeypatch, capturing):
    """Big-M launches cannot be captured: a graph that would record one fails
    (graphs are recorded at startup), instead of falling back. Eager big-M
    steps and captured steps below the threshold run the kernel. The
    threshold is AITER's `ceil(rows / tp) >= bigm_m`: 8189 rows at TP4."""
    backend, layer, runtime = _tp_forward_backend(monkeypatch, capturing)
    for rows in (1, 8188):
        backend.forward(
            layer,
            torch.zeros(rows, 8, dtype=torch.bfloat16),
            torch.zeros(rows, 128),
            {},
        )
    assert runtime.forward.call_count == 2
    for rows in range(8189, 8193):
        big = partial(
            backend.forward,
            layer,
            torch.zeros(rows, 8, dtype=torch.bfloat16),
            torch.zeros(rows, 128),
            {},
        )
        if not capturing:
            big()
            continue
        with pytest.raises(
            RuntimeError, match=f"{rows}-row CUDA graph reaches AITER's big-M"
        ):
            big()
    assert runtime.forward.call_count == (2 if capturing else 6)


def test_tp_steps_count_one_launch_a_layer_and_their_coverage(monkeypatch, host_copies):
    monkeypatch.setattr(fusion, "RESET_LAUNCHES", 8)
    runtime = _tp_runtime(
        max_local=4096, bigm_m=2048,
        reset=Mock(), error_flag=lambda: torch.zeros(1, dtype=torch.int32),
        poll_errors=lambda: 0,
    )  # fmt: skip
    backend = _tp_backend(runtime, layers=3)
    for rows in (1, 8192, 0):
        backend.before_step(rows)
    assert backend.launches == 6
    assert backend.coverage == {"small-batch engine": [1, 1], "big-M": [1, 8192]}
    backend.before_step(65)
    runtime.reset.assert_called_once_with()
    assert backend.launches == 0


def test_tp_runtime_is_the_ar_kernel_with_the_shared_expert(monkeypatch, sp_modules):
    runtime = Mock(
        max_local_tokens=8192,
        bigm_m=2048,
        cfg=SimpleNamespace(world_size=4, rank=0),
        **{"poll_errors.return_value": 0},
    )
    factory = Mock(return_value=runtime)
    shared = {"w1_shared": 5}
    layer, initialize = _initialize(
        monkeypatch, sp_modules, factory, 32768, tp=True, shared=shared
    )
    vars(layer).update(vars(_tp_servable_layer(sp_modules.moe)))
    backend = initialize()
    cfg = factory.call_args.args[0]
    assert (cfg["comm_mode"], cfg["comm_dtype"], cfg["act_dtype"]) == (
        "ar",
        "bf16",
        "auto",
    )
    # 4 routed experts + the shared one, top-4 + 1; AITER's own big-M threshold.
    assert (cfg["experts"], cfg["topk"]) == (5, 5)
    assert "bigm_min_tokens" not in cfg and cfg["max_local_tokens"] == 8192
    assert factory.call_args.kwargs["w1_shared"] == 5
    # Every local row count of the small-batch engine (below big-M's 2048).
    assert list(runtime.prepare.call_args.args[0]) == list(range(1, 2048))
    # The MoE block calls it; its FusedMoE keeps its own forward.
    block = initialize.args[0].modules()[-1]
    assert isinstance(backend, TPMegaMoE) and block.tp_mega_backend is backend
    assert layer.sp_mega_moe is None
    assert backend.bigm_rows == 8189 and backend.max_rows == 32768
    # One route scratch for the largest step, allocated at setup.
    assert backend._route_scratch[1].shape == (32768, 5)


def test_a_failed_sp_prefill_runtime_setup_closes_nothing(monkeypatch, sp_modules):
    """With SP prefill the TP runtime is followed by an ag_rs one. A setup
    failure there propagates as AITER raised it and closes neither runtime:
    close() is collective, and a rank that failed alone must not wait in it."""
    runtime = Mock(
        max_local_tokens=8192,
        bigm_m=2048,
        cfg=SimpleNamespace(world_size=4, rank=0),
        **{"poll_errors.return_value": 0},
    )
    factory = Mock(side_effect=[runtime, _AiterError("ag_rs warmup timed out")])
    layer, initialize = _initialize(
        monkeypatch, sp_modules, factory, 32768, tp=True, shared={"w1_shared": 5}
    )
    vars(layer).update(vars(_tp_servable_layer(sp_modules.moe)))
    initialize.args[0].modules().append(
        SimpleNamespace(sp_state=SimpleNamespace(supported=True))
    )
    with pytest.raises(_AiterError, match="ag_rs warmup timed out"):
        initialize()
    assert factory.call_args.args[0]["comm_mode"] == "ag_rs"
    runtime.close.assert_not_called()


def test_tp_refuses_a_fused_shared_expert(monkeypatch, sp_modules):
    _, initialize = _initialize(monkeypatch, sp_modules, Mock(), tp=True)
    with pytest.raises(RuntimeError, match="with TP: experts: needs the MXFP8") as e:
        initialize()
    # Other models run MegaMoE under EP: the refusal says so.
    assert "--enable-expert-parallel" in str(e.value)


def test_tp_routing_memory_is_one_scratch_for_every_step(monkeypatch):
    """Every step, eager or recorded into a graph, of any row count, routes
    into the first rows of one persistent scratch allocated at setup (before
    the KV pool is sized): nothing is allocated per row count, and the shared
    column the kernel reads is the one filled at setup."""
    import aiter

    from atom.utils import forward_context

    def gating(weights, ids, logits, *args, **kw):
        weights.fill_(0.5)
        ids.copy_(torch.arange(weights.shape[1], dtype=torch.int32))

    monkeypatch.setattr(aiter, "topk_gating", gating, raising=False)
    monkeypatch.setattr(forward_context, "pass_scheduled_tokens_gpu", lambda r: None)
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    # 6144 + 2048 rows a step at most (2048 local), big-M from 8192 rows.
    backend = _tp_backend(_tp_runtime(max_local=2048, bigm_m=2048))
    layer = _tp_layer(
        e_score_correction_bias=None,
        renormalize=True,
        routed_scaling_factor=1.0,
        scoring_func="sigmoid",
    )
    scratch_weights, scratch_ids = backend._route_scratch
    assert scratch_ids.shape == (8192, 5)
    allocations = Mock(wraps=torch.ones)
    monkeypatch.setattr(torch, "ones", allocations)
    # Decode / captured sizes, eager prefill no graph serves (3073..6144)
    # and big-M.
    for capture, start in [(True, 1), (True, 512), (False, 1), (False, 3073)]:
        capturing[0] = capture
        for rows in (start, start + 1, 6144, 8192):
            weights, ids = backend._routes(layer, torch.zeros(rows, 128))
            assert weights.shape == (rows, 5) and ids.shape == (rows, 5)
            assert weights.data_ptr() == scratch_weights.data_ptr()
            assert ids.data_ptr() == scratch_ids.data_ptr()
            assert (ids[:, 4] == 128).all() and (weights[:, 4] == 1.0).all()
            assert (ids[:, :4] == torch.arange(4)).all()
    allocations.assert_not_called()
    with pytest.raises(ValueError, match="8193-row step exceeds the 8192 rows"):
        backend._route_pair(8193)


def test_tp_refuses_a_gpu_aiter_has_no_kernel_for(monkeypatch, sp_modules):
    factory = Mock()
    layer, initialize = _initialize(
        monkeypatch, sp_modules, factory, tp=True, shared={"w1_shared": 5}
    )
    vars(layer).update(vars(_tp_servable_layer(sp_modules.moe)))
    sys.modules["aiter.ops.flydsl.mega_moe_tp"].mega_moe_tp_supported = lambda: False
    with pytest.raises(
        RuntimeError, match="with TP: AITER's MegaMoeTP kernel does not"
    ):
        initialize()
    factory.assert_not_called()


def test_tp_refuses_a_step_budget_past_the_runtime(monkeypatch, sp_modules):
    """Every step runs MegaMoE, so the largest one must fit: 32768 rows a step
    against a runtime holding 1024 local rows (4096 at TP4), no big-M."""
    runtime = Mock(
        max_local_tokens=1024,
        bigm_m=0,
        cfg=SimpleNamespace(world_size=4, rank=0),
        **{"poll_errors.return_value": 0},
    )
    layer, initialize = _initialize(
        monkeypatch, sp_modules, Mock(return_value=runtime), 32768, tp=True,
        shared={"w1_shared": 5},
    )  # fmt: skip
    vars(layer).update(vars(_tp_servable_layer(sp_modules.moe)))
    with pytest.raises(RuntimeError, match="32768-row step exceeds the 4096 rows"):
        initialize()
    runtime.close.assert_called_once_with()
    assert layer.sp_mega_moe is None
