# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Routed-expert replay's runner hook: which models it takes, its KV budget and
buffer, and where `ModelRunner` runs it."""

import ast
import inspect
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from torch import nn

from atom.model_engine import routed_experts as r3
from atom.model_engine.routed_experts import (
    RoutedExpertsRunnerHook,
    RoutesRequest,
    runner_step_hooks,
    scheduler_output_hooks,
)
from atom.model_ops.fused_moe.routed_experts_capturer import (
    ROUTES_VIEW_ATTR,
    UNCAPTURED,
    capture_bytes_per_kv_block,
    capture_row_bytes,
)
from atom.rollout import memory_manager
from atom.rollout.memory_manager import MemoryManagerMixin
from atom.utils import forward_context as fc

NUM_LAYERS, TOP_K, BLOCK_SIZE = 3, 2, 4


def _moe(layer_id, **overrides):
    moe = nn.Module()
    moe.prefix = f"model.layers.{layer_id}.mlp.experts"
    moe.top_k = TOP_K
    moe.fused_route = None
    moe.quant_method = SimpleNamespace(
        select_experts=lambda layer, x, logits: (x, logits), use_flydsl_herd=True
    )
    for name, value in overrides.items():
        setattr(moe, name, value)
    return moe


def _runner(monkeypatch, moes, rank=0, **overrides):
    monkeypatch.setattr(r3, "fused_moe_modules", lambda model: list(model))
    fields = {
        "model": nn.ModuleList(moes),
        "rank": rank,
        "block_size": BLOCK_SIZE,
        "device": "cpu",
        "hf_text_config": SimpleNamespace(num_hidden_layers=NUM_LAYERS),
        "attn_metadata_builder": SimpleNamespace(
            supplies_token_slots=True, release_kv_pools=lambda: None
        ),
    }
    return SimpleNamespace(**{**fields, **overrides})


@pytest.mark.parametrize("enabled", [False, True])
def test_hooks_exist_only_with_the_flag(enabled):
    config = SimpleNamespace(enable_return_routed_experts=enabled)
    assert len(runner_step_hooks(object(), config)) == enabled
    assert len(scheduler_output_hooks(config)) == enabled


@pytest.mark.parametrize("rank", [0, 1])
def test_only_tp_rank0_binds_the_capture_buffer(rank, monkeypatch):
    """Every rank plans the same geometry and turns HERD off, so the ranks run
    the same experts; only rank 0 exports, so only its layers get a view."""
    moes = [_moe(0), _moe(2)]
    hook = RoutedExpertsRunnerHook(_runner(monkeypatch, moes, rank))

    hook.bind_kv_cache(2)

    assert not any(moe.quant_method.use_flydsl_herd for moe in moes)
    if rank == 0:
        assert hook.capturer.buffer.shape == (2 * BLOCK_SIZE + 1, NUM_LAYERS, TOP_K)
        for moe, layer_id in zip(moes, (0, 2)):
            view = getattr(moe, ROUTES_VIEW_ATTR)
            assert view.data_ptr() == hook.capturer.buffer[:, layer_id].data_ptr()
    else:
        assert hook.capturer is None
        assert not any(hasattr(moe, ROUTES_VIEW_ATTR) for moe in moes)


@pytest.mark.parametrize("rank", [0, 1])
def test_a_rank_is_charged_what_it_allocates_or_reports_the_rest(rank, monkeypatch):
    """Every rank plans the capture rows; `unallocated_bytes` is the part of
    that charge the KV cross-check must not expect on this one."""
    num_blocks = 2
    hook = RoutedExpertsRunnerHook(_runner(monkeypatch, [_moe(0)], rank))
    (spec,) = hook.sub_pool_specs()
    assert spec.entry_bytes == capture_bytes_per_kv_block(BLOCK_SIZE, NUM_LAYERS, TOP_K)
    assert hook.fixed_bytes() == capture_row_bytes(NUM_LAYERS, TOP_K)

    hook.bind_kv_cache(num_blocks)

    allocated = 0 if hook.capturer is None else hook.capturer.buffer.nbytes
    pad_row = 0 if hook.capturer is None else hook.fixed_bytes()
    charged = num_blocks * spec.entry_bytes
    assert charged - hook.unallocated_bytes(num_blocks) == allocated - pad_row


@pytest.mark.parametrize("supplies", [False, True])
def test_geometry_reads_slots_through_a_wrapping_builder(supplies, monkeypatch):
    """A wrapping builder without the class attribute (V4's Mono one) answers
    for the builder it wraps."""

    class Wrapper:
        def __init__(self, native):
            self._native = native

        def __getattr__(self, name):
            return getattr(self._native, name)

    builder = Wrapper(SimpleNamespace(supplies_token_slots=supplies))
    hook = RoutedExpertsRunnerHook(
        _runner(monkeypatch, [_moe(0)], attn_metadata_builder=builder)
    )
    if supplies:
        assert hook.geometry() == (NUM_LAYERS, TOP_K)
    else:
        with pytest.raises(ValueError, match="per-token KV slots"):
            hook.geometry()


@pytest.mark.parametrize(
    "moes, match",
    [
        ([], "at least one FusedMoE"),
        ([_moe(NUM_LAYERS)], "outside the model's 3 decoder layers"),
        ([_moe(1), _moe(1)], "share decoder layer ids"),
        ([_moe(0, fused_route=lambda logits: None)], "routes in its own launch"),
    ],
)
def test_a_model_whose_routes_cannot_be_captured_is_refused(moes, match, monkeypatch):
    with pytest.raises(ValueError, match=match):
        RoutedExpertsRunnerHook(_runner(monkeypatch, moes)).geometry()


def _gathered_rows(hook, batch, slots):
    fc._forward_context = fc.ForwardContext(
        attn_metadata=SimpleNamespace(slot_mapping=slots)
    )
    try:
        hook.after_forward(batch)
    finally:
        fc.reset_forward_context()
    return hook._gathered


def test_after_forward_gathers_the_steps_and_the_prefix_rows(monkeypatch):
    """A request forwarding position 3 at slot 7, whose first three positions
    were a prefix hit on block 0."""
    runner = _runner(monkeypatch, [_moe(0)])
    runner.forward_vars = {"positions": SimpleNamespace(np=np.array([3]))}
    hook = RoutedExpertsRunnerHook(runner)
    hook.bind_kv_cache(2)
    hook.capturer.buffer[:, 0] = torch.arange(9).unsqueeze(-1)
    batch = SimpleNamespace(
        is_dummy_run=False,
        req_ids=[5],
        num_scheduled_tokens=np.array([1]),
        block_tables=[[0, 1]],
        extra_output=RoutesRequest([(0, 0, 3)], [2]),
    )

    (patch,) = _gathered_rows(hook, batch, torch.tensor([7, -1]))

    assert patch.req_ids.tolist() == [5, 5] and patch.starts.tolist() == [0, 3]
    assert patch.epochs.tolist() == [2, 2]
    assert patch.rows[:, 0, 0].tolist() == [0, 1, 2, 7]
    assert (patch.rows[:, 1] == UNCAPTURED).all()


def test_a_dummy_forward_gathers_nothing(monkeypatch):
    hook = RoutedExpertsRunnerHook(_runner(monkeypatch, [_moe(0)]))
    hook.bind_kv_cache(2)
    assert _gathered_rows(hook, SimpleNamespace(is_dummy_run=True), None) == []


def test_wake_binds_a_new_buffer_and_sleep_frees_the_old(monkeypatch):
    """Through the memory manager: sleep drops the buffer and every view of it,
    and wake's `allocate_kv_cache` binds one of the same shape."""

    class Runner(MemoryManagerMixin, SimpleNamespace):
        pass

    moe = _moe(1)
    fields = vars(_runner(monkeypatch, [moe]))
    runner = Runner(
        **fields,
        kv_cache=torch.empty(1),
        config=SimpleNamespace(
            num_kvcache_blocks=7,
            kv_transfer_config=None,
            sleep_keeps_memory_resident=False,
        ),
        label="test",
        req_graph=None,
    )
    hook = RoutedExpertsRunnerHook(runner)
    runner.step_hooks = (hook,)
    runner.allocate_kv_cache = lambda num_blocks, barrier=True: hook.bind_kv_cache(
        num_blocks
    )
    monkeypatch.setattr(memory_manager, "set_kv_cache_data", lambda _value: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, 1))
    runner.allocate_kv_cache(7)
    slept = hook.capturer

    runner._release_kv_cache()
    assert hook.capturer is None and getattr(moe, ROUTES_VIEW_ATTR) is None

    runner._resume_kv_cache(runner._kv_cache_num_blocks)
    assert hook.capturer is not slept
    assert hook.capturer.buffer.shape == slept.buffer.shape
    view = getattr(moe, ROUTES_VIEW_ATTR)
    assert view.data_ptr() == hook.capturer.buffer[:, 1].data_ptr()


def test_the_forward_runs_its_hooks_before_the_drafter_and_the_sampler():
    """The drafter's propose rewrites this forward's `slot_mapping` in place,
    for a middle chunk too, and `postprocess` records the event the token copy
    waits on: rows gathered after either would be wrong or race the copy."""
    from aiter_stub import atom_without_aiter

    with atom_without_aiter() as load:
        runner_module = load("atom.model_engine.model_runner")
    source = textwrap.dedent(inspect.getsource(runner_module.ModelRunner.forward))
    lines = {
        node.func.attr: node.lineno
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert lines["run_model"] < lines["after_forward"]
    assert lines["after_forward"] < lines["propose_draft_token_ids"]
    assert lines["after_forward"] < lines["postprocess"]
