# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU contracts for FlashDep4RuntimeModel, FlashDep4DSpark, and DEP4 capture."""

from __future__ import annotations

import importlib
import sys
import threading
from contextlib import contextmanager, nullcontext
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from aiter_stub import atom_under_stubs


@pytest.fixture
def load_atom():
    with atom_under_stubs() as load:
        yield load


def _empty_module(cls):
    obj = cls.__new__(cls)
    torch.nn.Module.__init__(obj)
    return obj


@pytest.fixture
def active(load_atom, monkeypatch):
    flash_dep4 = load_atom("atom.models.deepseek_v41.flash_dep4")
    state = threading.local()

    def is_active():
        return getattr(state, "active", False)

    @contextmanager
    def decode_scope(*, prepare=False):
        assert not is_active()
        state.active = True
        state.last_prepare = prepare
        try:
            yield
        finally:
            state.active = False

    monkeypatch.setattr(
        flash_dep4,
        "dep4",
        NS(
            decode_scope=decode_scope,
            active=is_active,
            reserve_bytes=lambda *a, **kw: 25 << 30,
        ),
    )
    return is_active


def _context(mode=None, *, prefill=False, draft=False, unified=True):
    return NS(
        is_prefill=prefill,
        is_draft=draft,
        forward_mode=mode,
        running_tokens_are_unified=unified,
    )


def test_dep4_draft_subclass_scopes_only_proposer_entry(load_atom, active, monkeypatch):
    """FlashDep4DSpark overrides block_backbone via subclass without instance rebinding."""
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    dispatch = load_atom("atom.models.deepseek_v41.mono.dispatch")
    dspark_mod = load_atom("atom.models.deepseek_v41.dspark")
    flash_dep4 = load_atom("atom.models.deepseek_v41.flash_dep4")

    monkeypatch.setattr(
        dspark_mod.DeepseekV41DSpark, "block_backbone", lambda self, *_: active()
    )
    draft = _empty_module(flash_dep4.FlashDep4DSpark)
    draft.head_and_sample = lambda out, *_: out
    draft.block_size = 5
    assert "block_backbone" not in vars(draft)

    model = _empty_module(flash_dep4.FlashDep4RuntimeModel)
    fc = NS(context=_context(), in_hipgraph=True)
    monkeypatch.setattr(flash_dep4, "get_forward_context", lambda: fc)
    config_mod = load_atom("atom.config")
    monkeypatch.setattr(config_mod, "QuantizationConfig", lambda *a, **kw: None)
    fixture = Path(__file__).resolve().parent / "models/deepseek_v41/fixtures"
    atom_cfg = config_mod.Config(
        model=str(fixture),
        tensor_parallel_size=1,
        parallel_config=config_mod.ParallelConfig(data_parallel_size=4),
        enable_dp_attention=True,
        enable_expert_parallel=True,
        kv_cache_dtype="fp4",
        index_cache_dtype="fp4",
        enforce_eager=True,
    )

    assert (
        dispatch.install_mono_decode(
            model, atom_cfg, NS(model=draft), metadata_builder=None
        )
        is model
    )
    assert "block_backbone" not in vars(draft)
    assert draft.block_backbone(None, None, 5) is True
    assert not active()
    assert draft.forward_spec(None, None) is False


def test_flash_dspark_post_w4_uses_envs_and_isinstance(load_atom, monkeypatch):
    """_project_context_kv checks envs.ATOM_USE_MODEL_SENSITIVE_RMSNORM and isinstance(..., RMSNorm)."""
    flash_common = load_atom("atom.models.deepseek_v41.flash_common")
    flash_dep4 = load_atom("atom.models.deepseek_v41.flash_dep4")

    class _MtpStage(torch.nn.Module):
        def __init__(self, norm):
            super().__init__()
            self.main_norm = norm

    draft = _empty_module(flash_dep4.FlashDep4DSpark)
    taps_proj = torch.ones((1, 4, 16), dtype=torch.bfloat16)
    draft._project_taps = lambda taps: taps_proj
    layernorm = load_atom("atom.model_ops.layernorm")
    monkeypatch.setattr(
        layernorm, "get_tensor_model_parallel_world_size", lambda: 1, raising=False
    )
    real_norm = flash_common.RMSNorm(16, 1e-6)
    draft.mtp = torch.nn.ModuleList([_MtpStage(real_norm)])

    q_fp8 = torch.zeros((1, 4, 16), dtype=torch.uint8)
    q_scl = torch.ones((1, 4, 1), dtype=torch.uint8)
    fused_spy = Mock(return_value=(q_fp8, q_scl))
    linear_calls = []

    def fake_linear(x, w, ws, **kw):
        linear_calls.append((x, kw))
        return torch.zeros((1, 4, 6), dtype=torch.bfloat16)

    weight = NS(is_shuffled=True)
    monkeypatch.setattr(flash_common, "try_rmsnorm_mxfp8_bf16", fused_spy)
    monkeypatch.setattr(flash_common, "native_quant_linear", fake_linear)

    monkeypatch.setenv("ATOM_USE_MODEL_SENSITIVE_RMSNORM", "0")
    out = draft._project_context_kv([taps_proj], weight, "ws", 32, 3, 2)
    assert out.shape == (1, 4, 3, 2)
    fused_spy.assert_called_once()
    assert linear_calls[-1][0] is q_fp8
    assert linear_calls[-1][1]["x_scale"] is q_scl

    # ATOM_USE_MODEL_SENSITIVE_RMSNORM=1 skips fusion via envs registry.
    fused_spy.reset_mock()
    monkeypatch.setenv("ATOM_USE_MODEL_SENSITIVE_RMSNORM", "1")
    monkeypatch.setattr(real_norm, "forward", lambda x: x)
    draft._project_context_kv([taps_proj], weight, "ws", 32, 3, 2)
    fused_spy.assert_not_called()

    # Non-RMSNorm module with class name spoofed still fails isinstance(norm_op, RMSNorm).
    monkeypatch.setenv("ATOM_USE_MODEL_SENSITIVE_RMSNORM", "0")
    FakeRMSNorm = type("RMSNorm", (torch.nn.Module,), {"forward": lambda self, x: x})
    draft.mtp = torch.nn.ModuleList([_MtpStage(FakeRMSNorm())])
    draft._project_context_kv([taps_proj], weight, "ws", 32, 3, 2)
    fused_spy.assert_not_called()


@pytest.mark.parametrize(
    "prefill,peer,graph,expected",
    [
        (False, False, False, True),
        (False, False, True, True),
        (True, False, False, False),
        (False, True, False, False),
    ],
)
def test_live_runner(load_atom, monkeypatch, active, prefill, peer, graph, expected):
    runner_module = load_atom("atom.model_engine.model_runner")
    runtime_mod = load_atom("atom.models.deepseek_v41.runtime")
    flash_dep4 = load_atom("atom.models.deepseek_v41.flash_dep4")

    mode = NS(
        assert_shape_contract=Mock(),
        sync=NS(any_rank_has_prefill=peer or prefill, prefill_across_dp=[prefill]),
        is_prefill=prefill,
        use_cudagraph=graph,
        running_tokens=4,
        scheduled_tokens=4,
        pcp_groups=None,
        token_graph=graph or peer,
        prefill_token_graph=peer,
    )
    ctx = _context(mode, prefill=prefill)
    ctx.scheduled_bs = ctx.running_bs = 2
    ctx.scheduled_tokens = 4
    pos = torch.arange(4)
    ctx.positions = np.arange(4)
    fc = NS(context=ctx, attn_metadata=None, ubatch_slices=None, in_hipgraph=False)
    monkeypatch.setattr(runner_module, "get_forward_context", lambda: fc)
    monkeypatch.setattr(flash_dep4, "get_forward_context", lambda: fc)
    monkeypatch.setattr(
        runner_module, "get_pp_group", lambda: NS(world_size=1, is_first_rank=True)
    )
    monkeypatch.setattr(runner_module, "record_function", nullcontext)
    monkeypatch.setattr(runner_module, "build_run_label", Mock())
    monkeypatch.setattr(
        runtime_mod.DeepseekV41RuntimeModel,
        "forward",
        lambda self, ids, p, embeds=None: [active()],
    )

    runner = runner_module.ModelRunner.__new__(runner_module.ModelRunner)
    runner._step_override = None
    runner.config = NS(prefill_context_parallel_size=1)
    runner.sp_mega_moe = None
    runner._dynamic_chunking = Mock()
    runner._detailed_label_suffix = Mock()
    runner._is_pure_middle_chunk = lambda batch: False
    runner._tr_hybrid_active = lambda: graph
    runner._padded_inputs = lambda m: (pos, pos)
    runner.model = _empty_module(flash_dep4.FlashDep4RuntimeModel)
    assert runner.run_model(ctx.positions) == [expected]
    assert not active()

    # Non-admitted base DeepseekV41RuntimeModel never activates dep4 decode_scope.
    runner.model = _empty_module(runtime_mod.DeepseekV41RuntimeModel)
    assert runner.run_model(ctx.positions) == [False]


def test_capture_forward_cleans_up_mono_step_on_exception(
    load_atom, active, monkeypatch
):
    runtime_mod = load_atom("atom.models.deepseek_v41.runtime")
    flash_dep4 = load_atom("atom.models.deepseek_v41.flash_dep4")

    ended = []
    monkeypatch.setattr(
        flash_dep4, "end_moe_pre_mono_step", lambda dev: ended.append(("moe", dev))
    )
    monkeypatch.setattr(
        flash_dep4, "end_attn_mono_step", lambda dev: ended.append(("attn", dev))
    )
    fc = NS(context=_context(None), in_hipgraph=True)
    monkeypatch.setattr(flash_dep4, "get_forward_context", lambda: fc)
    monkeypatch.setattr(
        runtime_mod.DeepseekV41RuntimeModel,
        "forward",
        Mock(side_effect=RuntimeError("capture step boom")),
    )
    model = _empty_module(flash_dep4.FlashDep4RuntimeModel)
    ids = torch.zeros(4, dtype=torch.long)
    with pytest.raises(RuntimeError, match="capture step boom"):
        model(ids, ids)
    assert ended == [("moe", ids.device), ("attn", ids.device)]


@pytest.mark.parametrize("hybrid", [False, True])
@pytest.mark.parametrize("admitted_dep4", [False, True])
def test_capture_cudagraph_lifecycle(load_atom, monkeypatch, hybrid, admitted_dep4):
    flash_runner = load_atom("atom.models.deepseek_v41.flash_runner")
    flash_profile = load_atom("atom.models.deepseek_v41.flash_profile")

    events = []
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.dsv41_moe_pre_mono",
        NS(
            prepare_moe_pre_mono=lambda dev, max_rows: (
                events.append(("prep_moe", max_rows)) or True
            ),
            finish_capture=lambda idx, r: (
                events.append("fin_moe") or {"prepared_devices": [0]}
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.dsv41_attn_mono",
        NS(
            prepare_attn_mono=lambda dev, max_rows: (
                events.append(("prep_attn", max_rows)) or True
            ),
            finish_capture=lambda idx, r: (
                events.append("fin_attn") or {"prepared_devices": [0]}
            ),
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "aiter.ops.flydsl.dep4",
        NS(finish_capture=lambda idx, r: events.append("fin_dep4")),
    )
    monkeypatch.setattr(
        flash_runner.ModelRunner,
        "capture_cudagraph",
        lambda self, profile=True: events.append("base_capture") or "graphs",
    )
    monkeypatch.setattr(flash_runner.torch.distributed, "is_initialized", lambda: False)

    runner = flash_runner.FlashModelRunner.__new__(flash_runner.FlashModelRunner)
    runner._flash_profile = flash_profile.FlashProfile(
        mode="dep4" if admitted_dep4 else "tp4_c16"
    )
    runner.config = NS(max_num_seqs=64, speculative_config=NS(num_speculative_tokens=5))
    runner.device = torch.device("cuda", 0)
    runner.rank = 0
    runner._tr_hybrid_active = lambda: hybrid

    assert runner.capture_cudagraph() == "graphs"
    if not admitted_dep4:
        assert events == ["base_capture"]
    elif hybrid:
        assert events == [
            ("prep_moe", 384),
            "base_capture",
            "fin_dep4",
            "fin_moe",
            "fin_attn",
        ]
    else:
        assert events == [
            ("prep_moe", 384),
            ("prep_attn", 384),
            "base_capture",
            "fin_dep4",
            "fin_moe",
            "fin_attn",
        ]

    if admitted_dep4:
        votes = []
        with monkeypatch.context() as mp:
            par_mod = importlib.import_module("aiter.dist.parallel_state")
            mp.setattr(flash_runner.torch.distributed, "is_initialized", lambda: True)
            mp.setattr(
                par_mod,
                "get_world_group",
                lambda: NS(world_size=4, cpu_group="world_cpu"),
                raising=False,
            )
            mp.setattr(
                flash_runner,
                "group_agree",
                lambda ok, grp: votes.append((ok, grp)) or False,
            )
            mp.setitem(
                sys.modules,
                "aiter.ops.dsv41_moe_pre_mono",
                NS(
                    prepare_moe_pre_mono=lambda dev, max_rows: False,
                    finish_capture=Mock(),
                ),
            )
            with pytest.raises(RuntimeError, match="pre-MoE monokernels"):
                runner.capture_cudagraph()
        assert votes == [(False, "world_cpu")]
