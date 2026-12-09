# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Which deployments and which steps the DeepSeek-V4.1 mono decode takes, and the weights its launches read.

Under in-place weight updates the layer kernel's launches read every weight in place: the compressor its bf16 norms,
the draft's context write each stage's own ``wkv`` rows (not DSpark's fused copy), the Engram gate ``q_weight`` and
``k_weight`` (not ``EngramOp.gate_weight``); its runner's audit refuses, under a runner that takes weight updates, a
weight it holds that is neither a parameter nor registered.
"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from conftest import gpu_stack_import, require_gpu_stack
from torch import nn

require_gpu_stack()

import atom.config
from atom.model_ops.moe import MegaMxfp4MoEMethod, Mxfp4MoEMethod
from atom.models.deepseek_v41.config import AttentionMode
from atom.models.deepseek_v41.mono import config as mono_config
from atom.models.deepseek_v41.mono import dispatch
from atom.models.deepseek_v41.mono import runner as mono_runner
from atom.models.deepseek_v41.mono import weights as mono_weights
from atom.models.deepseek_v41.mono.kernels.dims import Dims
from atom.models.deepseek_v41.mono.weight_refresh import (
    DerivedWeights,
    ParameterStorage,
)
from atom.mono.runtime import deployment
from atom.mono.runtime.consensus import MonoUnsupported


class _Mode:
    def __init__(self, piecewise):
        self.piecewise = piecewise

    def uses_tr_hybrid(self):
        return self.piecewise


_HF = {
    "sliding_window": 128,
    "index_topk": 512,
    "candidate_topk_blocks": 2048,
    "candidate_block_size": 8,
    "index_n_heads": 32,
    "index_head_dim": 128,
    "fp4ptpc": False,
    # V4.1-Flash's: the candidate producer (layer 20) at ratio 1
    "compress_ratios": [0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
    "candidate_source_layer_id": 20,
    "engram_layer_ids": [1, 14],
}


def _hf_with(name: str, value) -> SimpleNamespace:
    """V4.1-Flash's config with ``name`` set to ``value``."""
    hf = dict(_HF)
    hf[name] = value
    return SimpleNamespace(**hf)


# DP attention over 2 ranks with expert parallel, as a worker sees it once
# CoreManager has folded TP into DP
_DPA = {
    "tensor_parallel_size": 1,
    "enable_dp_attention": True,
    "enable_expert_parallel": True,
    "parallel_config": SimpleNamespace(data_parallel_size=2),
}


def _atom_config(**overrides):
    fields = {
        "tensor_parallel_size": 4,
        "enable_expert_parallel": False,
        "enable_dp_attention": False,
        "parallel_config": SimpleNamespace(data_parallel_size=1),
        "pipeline_parallel_size": 1,
        "is_multinode_tp": False,
        "decode_context_parallel_size": 1,
        "prefill_context_parallel_size": 1,
        "enable_tbo": False,
        "enable_tbo_decode": False,
        "eplb_enable": False,
        "moe_backend": "standard",
        "compilation_config": SimpleNamespace(level=0, cudagraph_mode=_Mode(False)),
        "kv_cache_dtype": "bf16",
        "index_cache_dtype": "fp8",
        "speculative_config": SimpleNamespace(
            method="dspark", num_speculative_tokens=5
        ),
        "dspark": SimpleNamespace(confidence_schedule=False, ragged=False),
        "hf_config": SimpleNamespace(**_HF),
        "max_model_len": 1 << 20,
    }
    fields.update(overrides)
    return SimpleNamespace(**fields)


@pytest.fixture
def native(monkeypatch):
    monkeypatch.setattr(deployment, "is_vllm", lambda: False)
    monkeypatch.setattr(deployment, "is_sglang", lambda: False)
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.setenv("ATOM_DSV41_SIDE_STREAMS", "0")


@pytest.mark.parametrize("tp", [2, 4, 8])
def test_supported_deployment_has_no_refusal(native, tp):
    assert mono_config.config_refusal(_atom_config(tensor_parallel_size=tp)) is None


def test_no_speculative_decoding_is_served(native):
    config = _atom_config(speculative_config=None)
    assert mono_config.config_refusal(config) is None


@pytest.mark.parametrize("tokens", [1, 3, 5, 7, 47])
def test_any_verify_within_a_step_is_served(native, tokens):
    spec = SimpleNamespace(method="dspark", num_speculative_tokens=tokens)
    assert mono_config.config_refusal(_atom_config(speculative_config=spec)) is None


@pytest.mark.parametrize(
    "schedule, ragged", [(True, False), (True, True), (False, True)]
)
def test_per_request_verify_lengths_are_served(native, schedule, ragged):
    # the target is routed by its rows, however they split into requests
    dspark = SimpleNamespace(confidence_schedule=schedule, ragged=ragged)
    assert mono_config.config_refusal(_atom_config(dspark=dspark)) is None


@pytest.mark.parametrize(
    "overrides, reason",
    [
        ({"tensor_parallel_size": 1}, "TP 1 not in"),
        ({"tensor_parallel_size": 3}, "query heads 64 is not divisible by TP 3"),
        ({"tensor_parallel_size": 16}, "wo_a groups 8 is not divisible by TP 16"),
        ({"enable_expert_parallel": True}, "expert parallel"),
        ({"parallel_config": SimpleNamespace(data_parallel_size=2)}, "DP"),
        (
            {**_DPA, "parallel_config": SimpleNamespace(data_parallel_size=4)},
            "DP attention 4 not in",
        ),
        ({"pipeline_parallel_size": 2}, "PP"),
        ({"decode_context_parallel_size": 2}, "decode CP"),
        ({"prefill_context_parallel_size": 2}, "prefill CP"),
        ({"is_multinode_tp": True}, "TP group spans nodes"),
        ({"enable_tbo": True}, "TBO"),
        ({"enable_tbo_decode": True}, "TBO"),
        (
            {
                "compilation_config": SimpleNamespace(
                    level=0, cudagraph_mode=_Mode(True)
                )
            },
            "TR_HYBRID",
        ),
        ({"kv_cache_dtype": "fp4"}, "kv cache"),
        ({"index_cache_dtype": "bf16"}, "index cache"),
        (
            {
                "speculative_config": SimpleNamespace(
                    method="mtp", num_speculative_tokens=5
                )
            },
            "speculative method mtp",
        ),
        (
            {"hf_config": _hf_with("fp4ptpc", True)},
            "FP4PTPC checkpoint's per-channel FP8 linears",
        ),
    ],
)
def test_unsupported_deployment_is_refused(native, overrides, reason):
    assert reason in mono_config.config_refusal(_atom_config(**overrides))


@pytest.mark.parametrize(
    "overrides, reason",
    [
        (
            {
                **_DPA,
                "eplb_enable": True,
                "eplb_config": SimpleNamespace(num_redundant_experts=8),
            },
            "EPLB with redundant experts",
        ),
        (
            {
                "speculative_config": SimpleNamespace(
                    method="dspark", num_speculative_tokens=48
                )
            },
            "a verify of more than 48 rows",
        ),
        ({"hf_config": _hf_with("index_topk", 1024)}, "attention keys"),
        ({"hf_config": _hf_with("engram_layer_ids", [0, 14])}, "an Engram layer 0"),
        ({"hf_config": _hf_with("candidate_topk_blocks", 1024)}, "indexer shape"),
        ({"hf_config": _hf_with("index_n_heads", 64)}, "indexer shape"),
        (
            # a producer whose ratio's FULL rows split would wait for its
            # blocks' scores on the other ranks for good
            {"hf_config": _hf_with("candidate_source_layer_id", 2)},
            "a candidate producer at a ratio whose rows split",
        ),
    ],
)
def test_atoms_kernel_constraints_refuse_atom_mono_alone(native, overrides, reason):
    # ATOM's kernels' constraints: the shared premises hold, the hi path may
    # still serve (``atom_refusal`` is checked after ``hi_gate``)
    config = _atom_config(**overrides)
    assert mono_config.config_refusal(config) is None
    assert reason in mono_config.atom_refusal(config)


def test_a_supported_deployment_has_no_atom_refusal(native):
    assert mono_config.atom_refusal(_atom_config()) is None


def test_dp_attention_with_expert_parallel_is_served(native):
    assert mono_config.config_refusal(_atom_config(**_DPA)) is None


def test_eplb_without_redundant_experts_is_served(native):
    config = _atom_config(
        **_DPA,
        eplb_enable=True,
        eplb_config=SimpleNamespace(num_redundant_experts=0),
    )
    assert mono_config.config_refusal(config) is None
    assert mono_config.atom_refusal(config) is None


def test_dp_attention_with_moe_tp_is_served(native):
    # the MoE TP over the DP ranks (no expert parallel)
    overrides = {**_DPA, "enable_expert_parallel": False}
    assert mono_config.config_refusal(_atom_config(**overrides)) is None


def test_moe_tp_weight_table_is_every_expert_at_a_share():
    table = mono_weights.expected(_v41_config(), AttentionMode.FULL, Dims(1), moe_tp=2)
    # every routed expert at half its width, the shared expert whole
    assert table["ffn.experts.w13_weight"][0] == (384, 2 * 1152, 2560)
    assert table["ffn.experts.w2_weight"][0] == (384, 5120, 576)
    assert table["ffn.shared_experts.gate_up_proj.weight"][0] == (2 * 2304, 5120)


def test_expert_parallel_weight_table_is_a_ranks_experts_whole():
    from atom.models.deepseek_v41.config import AttentionMode
    from atom.models.deepseek_v41.mono import weights

    table = weights.expected(_v41_config(), AttentionMode.FULL, Dims(1, 2))
    # half the routed experts, each at its whole (padded) width
    assert table["ffn.experts.w13_weight"][0] == (192, 2 * 2304, 2560)
    assert table["ffn.experts.w2_weight"][0] == (192, 5120, 1152)
    # the router scores every expert on every rank
    assert table["ffn.gate.weight"][0] == (384, 5120)
    assert table["ffn.gate.e_score_correction_bias"][0] == (384,)
    # attention whole on the rank: every head, every wo_a group
    assert table["attn.wq_b.weight"][0] == (64 * 512, 1280)
    assert table["attn.wo_b.weight"][0] == (5120, 8 * 1024)
    # the shared expert replicated at its whole width
    assert table["ffn.shared_experts.gate_up_proj.weight"][0] == (2 * 2304, 5120)


def test_switches_refuse(native, monkeypatch):
    monkeypatch.setenv("ATOM_MONO_ENABLE", "0")
    assert mono_config.config_refusal(_atom_config()) == "switched off"
    monkeypatch.setenv("ATOM_MONO_ENABLE", "1")
    monkeypatch.setenv("ATOM_DSV41_SIDE_STREAMS", "1")
    assert mono_config.config_refusal(_atom_config()) == "ATOM_DSV41_SIDE_STREAMS"


@pytest.mark.parametrize("arch", ["gfx942", "gfx1250"])
def test_other_archs_are_refused(native, monkeypatch, arch):
    monkeypatch.setattr(deployment, "_gfx", lambda: arch)
    assert mono_config.config_refusal(_atom_config()) == f"arch {arch}"


def test_plugin_mode_is_refused(native, monkeypatch):
    monkeypatch.setattr(deployment, "is_vllm", lambda: True)
    assert mono_config.config_refusal(_atom_config()) == "plugin mode"


# the deployment's plan as ``step_supported`` reads it: its widest step, DP
# attention's ranks (``build_plan.StepPlan``)
_PLAN = SimpleNamespace(max_rows=48, dp=1)


def _context(monkeypatch, *, prefill=False, ubatch=None, **step_fields):
    fields = {
        "decode": True,
        "tentative": True,
        "requests": [object()],
        "running_tokens": 6,
    }
    fields.update(step_fields)
    step = SimpleNamespace(**fields)
    fwd = SimpleNamespace(
        context=SimpleNamespace(is_prefill=prefill),
        ubatch_slices=ubatch,
        attn_metadata=SimpleNamespace(step=step, image_mask=None),
    )
    monkeypatch.setattr(dispatch, "get_forward_context", lambda: fwd)
    return fwd


def test_verify_step_is_routed(monkeypatch):
    _context(monkeypatch)
    assert dispatch.step_supported(6, _PLAN)


def test_plain_decode_step_is_routed(monkeypatch):
    # no drafter: a token a request, not a tentative verify
    _context(monkeypatch, tentative=False, requests=[object()] * 3, running_tokens=3)
    assert dispatch.step_supported(3, _PLAN)


def test_ragged_verify_step_is_routed(monkeypatch):
    # requests verifying 2, 4 and 1 + 5 tokens: 12 rows, split unevenly
    _context(monkeypatch, requests=[object()] * 3, running_tokens=12)
    assert dispatch.step_supported(12, _PLAN)


@pytest.mark.parametrize(
    "tokens, kwargs",
    [
        (5, {}),
        (12, {}),
        (6, {"prefill": True}),
        (6, {"ubatch": object()}),
        (6, {"decode": False}),
        (6, {"running_tokens": 12}),
    ],
)
def test_other_steps_keep_the_original_model(monkeypatch, tokens, kwargs):
    _context(monkeypatch, **kwargs)
    assert not dispatch.step_supported(tokens, _PLAN)


@pytest.mark.parametrize(
    "tokens, routed", [(6, True), (9, True), (12, True), (13, False), (18, False)]
)
def test_the_target_is_routed_by_its_rows_alone(monkeypatch, tokens, routed):
    # a padded graph width: neither the scheduled request count nor how the rows
    # split into requests is read, up to the plan's widest step
    _context(monkeypatch, running_tokens=tokens, requests=[object()])
    plan = SimpleNamespace(max_rows=12, dp=1)
    assert dispatch.step_supported(tokens, plan) is routed


class _DraftRunner:
    def __init__(self):
        self.rows = []

    def backbone(self, anchor_ids, anchor_positions, scheduled_tokens_gpu):
        assert scheduled_tokens_gpu is not None
        return "mono"


class _Draft(torch.nn.Module):
    block_size = 5
    draft_kv_dtype = "auto"

    def block_backbone(self, input_ids, positions, num_draft):
        return "original"


# the draft's plan: blocks of 5 rows, its widest step 8 of them
_DRAFT_PLAN = SimpleNamespace(max_rows=40, block_rows=5, dp=1)


@pytest.mark.parametrize("draft_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("requests, routed", [(1, True), (8, True), (9, False)])
def test_the_draft_is_routed_by_its_request_count(
    monkeypatch, prefill, requests, routed, draft_dtype
):
    # the target step before the draft pass (a prefill or a decode) is not read
    _context(monkeypatch, prefill=prefill)
    monkeypatch.setattr(
        dispatch, "pass_scheduled_tokens_gpu", lambda rows: torch.tensor([rows])
    )
    draft = _Draft()
    draft.draft_kv_dtype = draft_dtype
    routed = routed and draft_dtype != "fp8"
    model = dispatch.MonoDraftModel(draft, _DRAFT_PLAN)
    runner = _DraftRunner()
    model._mono = SimpleNamespace(
        runner=runner, ready=lambda rows: runner.rows.append(rows) or True
    )
    ids = torch.zeros(requests, dtype=torch.int64)
    out = model.block_backbone(ids, ids, None)
    assert out == ("mono" if routed else "original")
    assert runner.rows == ([requests * 5] if routed else [])


def test_the_draft_keeps_its_own_backbone_without_the_pass_row_count(monkeypatch):
    # rows that are not the pass's own (``pass_scheduled_tokens_gpu`` None):
    # the draft's own backbone, the runner never asked
    _context(monkeypatch)
    monkeypatch.setattr(dispatch, "pass_scheduled_tokens_gpu", lambda rows: None)
    model = dispatch.MonoDraftModel(_Draft(), _DRAFT_PLAN)
    model._mono = SimpleNamespace(
        runner=_DraftRunner(), ready=Mock(side_effect=AssertionError("asked"))
    )
    ids = torch.zeros(2, dtype=torch.int64)
    assert model.block_backbone(ids, ids, None) == "original"


def test_the_dp_mono_draft_returns_tensors_for_a_deferred_head(monkeypatch):
    monkeypatch.setattr(dispatch, "pass_scheduled_tokens_gpu", lambda rows: rows)
    draft = _Draft()
    plan = SimpleNamespace(max_rows=40, block_rows=5, dp=2)
    model = dispatch.MonoDraftModel(draft, plan)
    ids = torch.zeros(2, dtype=torch.int32)
    rows = (torch.empty(10, 3), torch.empty(2, 5, 3))
    runner = SimpleNamespace(
        backbone=Mock(return_value=object()), normed_rows=Mock(return_value=rows)
    )
    model._mono = SimpleNamespace(runner=runner, ready=lambda rows: True)
    draft.head_and_sample = Mock(return_value=ids)

    out = model.block_backbone(ids, ids, 5)
    assert out is rows
    runner.normed_rows.assert_called_once_with(runner.backbone.return_value, 2)
    assert model.head_and_sample(out, ids, 5) is ids
    draft.head_and_sample.assert_called_once_with(out, ids, 5, greedy=False)


@pytest.mark.parametrize("draft_dtype", ["auto", "fp8"])
@pytest.mark.parametrize("requests", [1, 8])
def test_explicit_fp8_draft_bypasses_hi_and_mono(monkeypatch, draft_dtype, requests):
    from atom.models.deepseek_v41.mono import hi_dispatch

    fwd = _context(monkeypatch)
    monkeypatch.setattr(hi_dispatch, "get_forward_context", lambda: fwd)
    fwd.attn_metadata.cache = object()
    fwd.attn_metadata.state_slot_out = torch.arange(requests)
    draft = _Draft()
    draft.draft_kv_dtype = draft_dtype
    draft.embed = torch.nn.Embedding(2, 4)
    draft._noise_embedding = lambda: None
    hook = SimpleNamespace(draft_serves=Mock(return_value=True), draft_run=Mock())
    model = hi_dispatch.HiDraftModel(draft, _DRAFT_PLAN, hook)
    model._mono = SimpleNamespace(
        ready=Mock(side_effect=AssertionError("unexpected Mono draft"))
    )
    ids = torch.zeros(requests, dtype=torch.int64)
    result = model.block_backbone(ids, ids, None)
    model._mono.ready.assert_not_called()
    if draft_dtype == "fp8":
        assert result == "original"
        hook.draft_serves.assert_not_called()
        hook.draft_run.assert_not_called()
    else:
        assert result is hi_dispatch._HI_DRAFT
        hook.draft_serves.assert_called_once_with(requests, 5)
        hook.draft_run.assert_called_once()


def test_embeddings_or_images_keep_the_original_model(monkeypatch):
    fwd = _context(monkeypatch)
    assert not dispatch.step_supported(6, _PLAN, embeds=True)
    fwd.attn_metadata.image_mask = torch.zeros(6, dtype=torch.bool)
    assert not dispatch.step_supported(6, _PLAN)


def test_refused_deployment_is_not_wrapped(native, monkeypatch):
    model = torch.nn.Linear(2, 2)
    assert (
        dispatch.install_mono_decode(
            model, _atom_config(tensor_parallel_size=16), None, metadata_builder=None
        )
        is model
    )
    # the runner's staging buffers ATOM's mono install reads
    staged = {
        "outputs": None,
        "temperatures": SimpleNamespace(gpu=None),
        "top_ps": SimpleNamespace(gpu=None),
        "input_ids": SimpleNamespace(gpu=None),
    }
    builder = SimpleNamespace(model_runner=SimpleNamespace(forward_vars=staged))
    # the deployment's plan, made once at install (``runner.target_plan``)
    monkeypatch.setattr(dispatch, "target_plan", lambda *a: _PLAN)
    wrapped = dispatch.install_mono_decode(
        model, _atom_config(), None, metadata_builder=builder
    )
    assert isinstance(wrapped, dispatch.MonoDecodeModel)
    # attributes the runner never overrides pass through to the wrapped model
    assert wrapped.in_features == 2


def _v41_config():
    return SimpleNamespace(
        hidden_size=5120, hc_mult=4, num_attention_heads=64, o_groups=8,
        q_lora_rank=1280, head_dim=512, o_lora_rank=1024, n_routed_experts=384,
        moe_intermediate_size=2304, index_n_heads=32, index_head_dim=128,
    )  # fmt: skip


class _Block(torch.nn.Module):
    # the deployed routed experts: A8W4 (gate / up interleaved, MXFP8 activations)
    def __init__(
        self, table, mode, *, interleaved=True, fp8_activations=True, kept=None
    ):
        super().__init__()
        self.attn = SimpleNamespace(spec=SimpleNamespace(layer_id=2, mode=mode))
        # ``kept``: the routed experts' tensors the MoE keeps apart from the
        # parameters (MegaMoE's copies); else it reads the parameters
        method = SimpleNamespace(
            is_guinterleave=interleaved,
            fp8_activations=fp8_activations,
            routed_expert_copies=lambda experts: dict(kept or {}),
        )
        self.ffn = SimpleNamespace(experts=SimpleNamespace(quant_method=method))
        self.table = table

    def named_parameters(self):
        for name, (shape, dtype) in self.table.items():
            yield name, torch.empty(shape, dtype=dtype, device="meta")


def test_weight_table_is_the_loaded_tp4_shard():
    from atom.models.deepseek_v41.config import AttentionMode
    from atom.models.deepseek_v41.mono import weights

    table = weights.expected(_v41_config(), AttentionMode.FULL, Dims(4))
    # as a TP4 server loads them (the p1 weight manifest)
    assert table["attn.wqkv_a.weight"] == ((1792, 5120), torch.float8_e4m3fn)
    assert table["attn.wo_a.weight_scale"] == ((64, 128), torch.float8_e8m0fnu)
    assert table["ffn.experts.w13_weight"] == (
        (384, 1280, 2560),
        torch.float4_e2m1fn_x2,
    )
    assert table["ffn.experts.w2_weight"] == ((384, 5120, 320), torch.float4_e2m1fn_x2)
    assert table["ffn.shared_experts.w2.weight_scale"] == (
        (160, 18),
        torch.float8_e8m0fnu,
    )
    assert table["attn.indexer.wq_b.weight"] == ((4096, 1280), torch.float8_e4m3fn)
    window = weights.expected(_v41_config(), AttentionMode.WINDOW, Dims(4))
    assert "attn.indexer.wq_b.weight" not in window


@pytest.mark.parametrize(
    "tp, name, shape",
    [
        (2, "attn.wq_b.weight", (32 * 512, 1280)),
        (2, "attn.wo_b.weight", (5120, 4096)),
        (2, "ffn.experts.w2_weight", (384, 5120, 576)),
        (8, "attn.attn_sink", (8,)),
        (8, "attn.wo_a.weight", (1024, 4096)),
        # 288 padded to the 128-k MXFP4 step
        (8, "ffn.experts.w13_weight", (384, 768, 2560)),
        # the shared expert's 288 padded by the loader to the group32 FP8 GEMM's 64-k step
        (8, "ffn.shared_experts.w2.weight_scale", (160, 10)),
        (8, "ffn.shared_experts.gate_up_proj.weight", (640, 5120)),
    ],
)
def test_weight_table_follows_the_tp_size(tp, name, shape):
    from atom.models.deepseek_v41.config import AttentionMode
    from atom.models.deepseek_v41.mono import weights

    assert (
        weights.expected(_v41_config(), AttentionMode.FULL, Dims(tp))[name][0] == shape
    )


def test_a_weight_off_the_table_is_refused():
    from atom.models.deepseek_v41.config import AttentionMode
    from atom.models.deepseek_v41.mono import weights
    from atom.mono.runtime.consensus import MonoUnsupported

    table = weights.expected(_v41_config(), AttentionMode.FULL, Dims(4))
    weights.bind_layer(_Block(table, AttentionMode.FULL), _v41_config(), Dims(4))
    for name, change in (
        ("attn.wq_b.weight", ((8192, 1024), torch.float8_e4m3fn)),
        ("attn.attn_sink", ((16,), torch.bfloat16)),
    ):
        bad = dict(table)
        bad[name] = change
        with pytest.raises(MonoUnsupported, match=name):
            weights.bind_layer(_Block(bad, AttentionMode.FULL), _v41_config(), Dims(4))
    missing = {k: v for k, v in table.items() if k != "ffn_norm.weight"}
    with pytest.raises(MonoUnsupported, match="no ffn_norm.weight"):
        weights.bind_layer(_Block(missing, AttentionMode.FULL), _v41_config(), Dims(4))


@pytest.mark.parametrize(
    "interleaved, fp8_activations", [(False, False), (True, False), (False, True)]
)
def test_routed_experts_off_a8w4_are_refused(interleaved, fp8_activations, monkeypatch):
    from atom.models.deepseek_v41.config import AttentionMode
    from atom.models.deepseek_v41.mono import weights
    from atom.mono.runtime.consensus import MonoUnsupported

    monkeypatch.setattr(atom.config, "_current_atom_config", _atom_config())
    table = weights.expected(_v41_config(), AttentionMode.FULL, Dims(4))
    block = _Block(
        table,
        AttentionMode.FULL,
        interleaved=interleaved,
        fp8_activations=fp8_activations,
    )
    with pytest.raises(MonoUnsupported, match="not A8W4"):
        weights.bind_layer(block, _v41_config(), Dims(4))


def _mega_copies(table, w13_shape=None):
    """MegaMoE's routed experts: its copies hold them, the parameters are
    released to (0,) (``MegaMxfp4MoEMethod._process_weight_layout_after_loading``)."""
    released = dict(table)
    kept = {}
    for name in ("w13_weight", "w2_weight"):
        shape, dtype = table[f"ffn.experts.{name}"]
        released[f"ffn.experts.{name}"] = ((0,), dtype)
        kept[name] = torch.empty(shape, dtype=dtype, device="meta")
        kept[f"{name}_scale"] = torch.empty((1,), dtype=torch.uint8, device="meta")
    if w13_shape is not None:
        kept["w13_weight"] = torch.empty(
            w13_shape, dtype=kept["w13_weight"].dtype, device="meta"
        )
    return released, kept


def test_routed_experts_are_read_where_the_moe_keeps_them():
    from atom.models.deepseek_v41.config import AttentionMode
    from atom.models.deepseek_v41.mono import weights

    table = weights.expected(_v41_config(), AttentionMode.FULL, Dims(4))
    released, kept = _mega_copies(table)
    block = _Block(released, AttentionMode.FULL, kept=kept)
    bound = weights.bind_layer(block, _v41_config(), Dims(4))
    for name, tensor in kept.items():
        assert bound[f"ffn.experts.{name}"] is tensor


def test_kept_routed_experts_off_the_table_are_refused():
    from atom.models.deepseek_v41.config import AttentionMode
    from atom.models.deepseek_v41.mono import weights
    from atom.mono.runtime.consensus import MonoUnsupported

    table = weights.expected(_v41_config(), AttentionMode.FULL, Dims(4))
    shape = table["ffn.experts.w13_weight"][0]
    released, kept = _mega_copies(table, (shape[0] // 2, *shape[1:]))
    with pytest.raises(MonoUnsupported, match="ffn.experts.w13_weight"):
        weights.bind_layer(
            _Block(released, AttentionMode.FULL, kept=kept), _v41_config(), Dims(4)
        )


def test_only_mega_reads_routed_experts_outside_the_parameters():
    from atom.model_ops.moe import MegaMxfp4MoEMethod, Mxfp4MoEMethod

    names = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
    mega = ("_mega_w1", "_mega_w1_scale", "_mega_w2", "_mega_w2_scale")
    layer = SimpleNamespace(**{n: object() for n in names + mega})
    # the other MXFP4 paths read the parameters, as before
    assert Mxfp4MoEMethod.routed_expert_copies(None, layer) == {}
    copies = MegaMxfp4MoEMethod.routed_expert_copies(None, layer)
    assert copies == {n: getattr(layer, m) for n, m in zip(names, mega)}


def test_the_moe_backend_is_the_bound_layers_methods():
    def block(cls):
        method = cls.__new__(cls)
        return SimpleNamespace(
            ffn=SimpleNamespace(experts=SimpleNamespace(quant_method=method))
        )

    mega, plain = block(MegaMxfp4MoEMethod), block(Mxfp4MoEMethod)
    assert mono_runner.experts_on_mega([mega, mega])
    assert not mono_runner.experts_on_mega([plain, plain])
    # the plan's derivation never refuses; the runner refuses a mix as it binds
    assert not mono_runner.experts_on_mega([mega, plain])
    mono_runner.refuse_mixed_moe([mega, mega])
    mono_runner.refuse_mixed_moe([plain, plain])
    with pytest.raises(MonoUnsupported, match="some layers only"):
        mono_runner.refuse_mixed_moe([mega, plain])


@pytest.mark.parametrize("experts, served", [(384, True), (128, True), (256, False)])
def test_experts_without_a_route_lane_sort_are_refused(experts, served):
    # ATOM's MoE kernel alone needs the network: a runner refusal, not the
    # deployment's (``config_refusal`` also gates the hi path)
    if served:
        mono_weights.refuse_unsorted_experts(experts)
        return
    with pytest.raises(MonoUnsupported, match=f"{experts} routed experts"):
        mono_weights.refuse_unsorted_experts(experts)


# ---- the weights the layer kernel's launches read, under in-place weight updates

FP8, E8M0, BF16 = torch.float8_e4m3fn, torch.float8_e8m0fnu, torch.bfloat16
HIDDEN, KV_DIM, Q_LORA = 5120, 512, 1280


def _fp8(rows: int, cols: int, fill: int = 0):
    w = nn.Parameter(
        torch.full((rows, cols), fill, dtype=torch.uint8).view(FP8),
        requires_grad=False,
    )
    w.is_shuffled = True  # (on the parameter: a new tensor would not carry it)
    return w


def _e8m0(rows: int, cols: int):
    return nn.Parameter(
        torch.full((rows, cols), 127, dtype=torch.uint8).view(E8M0), False
    )


class _CtxStage(nn.Module):
    """A draft stage's attention: ``wqkv_a`` = [wq_a; wkv] and the KV rows' view (``wkv_shard``)."""

    def __init__(self, layer_id: int, rmsnorm) -> None:
        super().__init__()
        self.wqkv_a = nn.Module()
        self.wqkv_a.weight = _fp8(Q_LORA + KV_DIM, HIDDEN, layer_id)
        self.wqkv_a.weight_scale = _e8m0((Q_LORA + KV_DIM) // 32, HIDDEN // 32)
        self.kv_norm = rmsnorm(KV_DIM, 1e-6)
        self.kv_norm.weight.data = self.kv_norm.weight.data.to(BF16)
        self.spec = SimpleNamespace(layer_id=layer_id)
        rows = self.wqkv_a.weight.data.narrow(0, Q_LORA, KV_DIM)
        rows.is_shuffled = True
        scale = self.wqkv_a.weight_scale.data.narrow(0, Q_LORA // 32, KV_DIM // 32)
        # a view, as ``LinearBase.shard_view`` makes it: kept out of ``_modules``
        object.__setattr__(
            self,
            "wkv_shard",
            SimpleNamespace(
                weight=rows, weight_scale=scale, native_a8_group_rows=32, bias=None
            ),
        )


class _CtxDraft(nn.Module):
    """DSpark's draft as the context write reads it: without the fused caches (any use would raise)."""

    def __init__(self, rmsnorm, dc) -> None:
        super().__init__()
        self.stages = nn.ModuleList(_CtxStage(40 + s, rmsnorm) for s in range(3))
        stage0 = nn.Module()
        stage0.main_proj = nn.Module()
        stage0.main_proj.weight = _fp8(HIDDEN, dc.K_PROJ)
        stage0.main_proj.weight_scale = _e8m0(HIDDEN // 32, dc.K_PROJ // 32)
        stage0.main_proj.bias = None
        stage0.main_norm = rmsnorm(HIDDEN, 1e-6)
        stage0.main_norm.weight.data = stage0.main_norm.weight.data.to(BF16)
        self.mtp = nn.ModuleList([stage0])
        cache = torch.zeros(64, dc.HALF, dtype=BF16)
        self.rope = SimpleNamespace(cos_cache=cache, sin_cache=cache.clone())

    @property
    def context_layers(self):
        return list(self.stages)

    def _context_kv_fusion(self):
        raise AssertionError("mono read DSpark's fused context KV copy")

    def _draft_kv_tail_fusion(self):
        raise AssertionError("mono read DSpark's stacked KV tail")


def _ctx_draft():
    dc = gpu_stack_import("atom.models.deepseek_v41.mono.kernels.draft_ctx")
    cls = gpu_stack_import("atom.model_ops.layernorm").RMSNorm

    def rmsnorm(dim, eps):
        """ATOM's RMSNorm as the launch reads it (its weight and eps), without
        the TP group its constructor asks for."""
        norm = cls.__new__(cls)
        nn.Module.__init__(norm)
        norm.weight = nn.Parameter(torch.ones(dim, dtype=BF16), requires_grad=False)
        norm.eps = eps
        return norm

    return _CtxDraft(rmsnorm, dc), dc


def test_draft_context_reads_each_stages_own_wkv(monkeypatch):
    launch = gpu_stack_import("atom.models.deepseek_v41.mono.draft_ctx_launch")
    draft, dc = _ctx_draft()
    monkeypatch.setattr(
        launch, "uncached_bytes", lambda n, dev: torch.zeros(n, dtype=torch.uint8)
    )

    assert launch.MonoDraftContext._refusal(draft) is None
    ctx = launch.MonoDraftContext(draft, 8, 6, "cpu")

    for s, stage in enumerate(draft.stages):
        w, ws = ctx.wkv[s]
        # the KV rows of the stage's own wqkv_a, in place: one contiguous run of the stored layout
        assert w.data_ptr() == stage.wqkv_a.weight.data_ptr() + Q_LORA * HIDDEN
        assert (
            ws.data_ptr()
            == stage.wqkv_a.weight_scale.data_ptr() + Q_LORA // 32 * HIDDEN // 32
        )
    storage = ParameterStorage(draft)
    assert all(t in storage for t in ctx.weight_pointers().values())
    assert set(dc.ABI.names) >= {"wk0", "wk1", "wk2", "wks0", "wks1", "wks2"}
    assert "wk" not in dc.ABI.names
    # stages of another layout are refused
    draft.stages[1].wkv_shard.weight.is_shuffled = False
    assert "stage 1 wkv" in launch.MonoDraftContext._refusal(draft)


def test_engram_gate_reads_q_and_k_in_place():
    eg = gpu_stack_import("atom.models.deepseek_v41.mono.kernels.engram")
    launch = gpu_stack_import("atom.models.deepseek_v41.mono.engram_launch")
    assert {"gate_q", "gate_k"} <= set(eg.ABI.names) and "gate_w" not in eg.ABI.names
    op = SimpleNamespace(
        wkv=SimpleNamespace(weight=torch.zeros(4), weight_scale=torch.zeros(4)),
        q_weight=torch.ones(4, HIDDEN, dtype=BF16),
        k_weight=torch.ones(4, HIDDEN, dtype=BF16),
        gate_weight=torch.ones(4, HIDDEN),
    )
    engram = launch.MonoEngram.__new__(launch.MonoEngram)
    engram.blocks = {1: SimpleNamespace(engram=op)}
    got = engram.weight_pointers()
    assert (
        got["engram 1 q_weight"] is op.q_weight
        and got["engram 1 k_weight"] is op.k_weight
    )
    assert not any(t is op.gate_weight for t in got.values())


def test_compressor_reads_its_norms_in_place():
    launch = gpu_stack_import("atom.models.deepseek_v41.mono.compress_launch")
    ip = gpu_stack_import("atom.models.deepseek_v41.mono.index_plan")
    comp = SimpleNamespace(
        ratio=2,
        wkv_gate=SimpleNamespace(weight=torch.zeros(2 * KV_DIM, HIDDEN, dtype=BF16)),
        ape=torch.zeros(2, KV_DIM),
        norm=SimpleNamespace(weight=torch.ones(KV_DIM, dtype=BF16), eps=1e-6),
    )
    indexer = SimpleNamespace(
        wk=SimpleNamespace(weight=torch.zeros(ip.DIM, KV_DIM, dtype=BF16)),
        k_norm=SimpleNamespace(weight=torch.ones(ip.DIM, dtype=BF16), eps=1e-6),
    )
    w = launch.compress_weights(SimpleNamespace(compressor=comp, indexer=indexer))
    assert w.norm_w is comp.norm.weight and w.k_norm_w is indexer.k_norm.weight
    # an f32 norm (a model that keeps it so) is not one the launch reads in place: refused
    comp.norm.weight = comp.norm.weight.float()
    assert (
        launch.compress_weights(SimpleNamespace(compressor=comp, indexer=indexer))
        is None
    )


def test_runner_audit_passes_in_place_weights_and_refuses_a_copy(monkeypatch):
    runner_module = gpu_stack_import("atom.models.deepseek_v41.mono.runner")
    votes = []
    monkeypatch.setattr(
        runner_module, "group_agree", lambda ok, group: votes.append(ok) or ok
    )
    model = nn.Linear(4, 4)

    def runner(layer_tensors):
        r = runner_module.V41MonoDecodeRunner.__new__(runner_module.V41MonoDecodeRunner)
        r.layers = [SimpleNamespace(layer_id=0, tensors=layer_tensors)]
        r.derived = DerivedWeights(True, models=(model, None))
        return r

    runner(dict(model.named_parameters()))._audit_bound()

    refused = runner({"weight": model.weight.detach().float().clone()})
    with pytest.raises(MonoUnsupported, match="layer 0 weight"):
        refused._audit_bound()
    # any other error is this rank's refusal too, chained to its cause
    broken = runner(None)
    with pytest.raises(MonoUnsupported, match="weight-update audit failed") as info:
        broken._audit_bound()
    assert info.value.__cause__ is not None
    # bind_agreed, which the audit runs under, takes every rank's verdict: the
    # audit casts none, or its vote would pair with another rank's single one
    assert votes == []
