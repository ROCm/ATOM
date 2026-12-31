# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Focused contracts for MiniMax-M3.1-Flash with its public DFlash2 draft."""

from __future__ import annotations

from types import MethodType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_under_stubs
from torch import nn

from tests.dflash2_profile_fixtures import (
    checkpoint_weight_names,
    dflash2_profile_configs,
)


def _profile(contract):
    return next(
        value
        for value in contract.DFLASH2_PROFILES
        if value.profile_id == "minimax_m31_flash"
    )


def test_published_minimax_global_scales_drive_real_cpu_dequant():
    with atom_under_stubs() as load:
        import aiter

        minimax = load("atom.models.minimax_m3.model")
        moe = load("atom.model_ops.moe")
        quant_spec = load("atom.quant_spec")
        quark_utils = load("atom.quantization.quark.utils")

    source = quant_spec.LayerQuantConfig(
        quant_type=aiter.QuantType.per_1x32,
        quant_dtype=quant_spec.NVFP4_DTYPE,
        is_dynamic=True,
        quant_method="quark",
    )
    layer = object.__new__(moe.FusedMoE)
    nn.Module.__init__(layer)
    layer.has_bias = False
    layer.quant_config = SimpleNamespace(online_quant=False)
    layer.prefix = "model.layers.3.block_sparse_moe.experts"
    layer.layer_quant_config = source
    layer.moe_parallel_config = SimpleNamespace(
        tp_size=1,
        tp_rank=0,
        ep_size=1,
        ep_rank=0,
        dp_rank=0,
        use_ep=False,
    )
    layer.expert_map = None
    method = moe.Nvfp4MoEMethod(source, SimpleNamespace())
    layer.quant_method = method
    layer.layer_name = layer.prefix
    layer.local_num_experts = 1
    method.create_weights(
        layer,
        num_experts=1,
        hidden_size=64,
        intermediate_size_per_partition=32,
        params_dtype=aiter.dtypes.fp4x2,
        weight_loader=layer.weight_loader,
    )

    mapping = minimax.make_minimax_m3_expert_params_mapping(1)
    prefixes = sorted(mapping, key=lambda entry: len(entry[1]), reverse=True)
    params = {
        "w1": layer.w13_weight_scale_2,
        "w3": layer.w13_weight_scale_2,
        "w2": layer.w2_weight_scale_2,
    }
    loaded = {"w1": 0.5, "w3": 1.5, "w2": 2.0}
    for shard_id, multiplier in loaded.items():
        checkpoint_name = (
            "model.layers.3.block_sparse_moe."
            f"experts.0.{shard_id}.weight_global_scale"
        )
        param_name, checkpoint_prefix, expert_id, mapped_shard = next(
            entry for entry in prefixes if entry[1] in checkpoint_name
        )
        mapped_name = checkpoint_name.replace(checkpoint_prefix, param_name)
        layer.weight_loader(
            params[shard_id],
            torch.tensor(multiplier),
            mapped_name,
            mapped_shard,
            expert_id,
        )

    packed_ones = torch.full((1, 32), 0x22, dtype=torch.uint8)
    block_scale = torch.full((1, 4), 2.0, dtype=torch.float8_e4m3fn)
    for shard_id, multiplier in loaded.items():
        stored = (
            layer.w13_weight_scale_2[0, 0 if shard_id == "w1" else 1]
            if shard_id != "w2"
            else layer.w2_weight_scale_2[0]
        )
        dequant = quark_utils.dequantize_nvfp4(
            packed_ones,
            block_scale,
            stored,
            out_dtype=torch.float32,
        )
        torch.testing.assert_close(
            dequant,
            torch.full((1, 64), 2.0 * multiplier),
            rtol=0,
            atol=0,
        )

    excluded = (
        "model.layers.3.block_sparse_moe.shared_experts.0.w1.weight_global_scale",
        "model.layers.0.mlp.gate_proj.weight_global_scale",
    )
    assert all(
        not any(prefix in name for _, prefix, _, _ in prefixes) for name in excluded
    )


def test_minimax_layer_owns_exact_target_tap_semantics():
    output = (torch.ones(3, 6144), torch.full((3, 6144), 2.0))
    expected = torch.full((3, 6144), 7.0)
    calls = []

    class MiniMaxLayer:
        @staticmethod
        def aux_hidden_state(observed):
            calls.append(observed)
            return expected

    actual = MiniMaxLayer().aux_hidden_state(output)
    assert actual is expected
    assert calls == [output]


def test_minimax_native_capture_uses_six_zero_based_post_layer_taps():
    with atom_under_stubs() as load:
        dflash = load("atom.models.dflash2.model")

    profile = _profile(dflash.dflash2_contract)
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile

    class MiniMaxLayer:
        @staticmethod
        def aux_hidden_state(output):
            hidden, residual = output
            return hidden + residual

    layers = [MiniMaxLayer() for _ in range(60)]
    spec = model.target_aux_capture_spec(
        (5, 16, 26, 37, 47, 58),
        6144,
        layers,
    )
    assert spec.layer_ids == (5, 16, 26, 37, 47, 58)
    tap = spec.extract((torch.ones(2, 6144), torch.full((2, 6144), 3.0)), layers[5])
    assert tap.shape == (2, 6144)
    assert torch.all(tap == 4)


def test_minimax_layer_tap_matches_tp_allreduce_plus_residual(monkeypatch):
    with atom_under_stubs() as load:
        minimax = load("atom.models.minimax_m3.model")

    monkeypatch.setattr(minimax, "get_tensor_model_parallel_world_size", lambda: 4)
    reduced = []

    def all_reduce(value):
        reduced.append(value)
        return value + 5

    monkeypatch.setattr(minimax, "tensor_model_parallel_all_reduce", all_reduce)
    hidden = torch.ones(2, 6144)
    residual = torch.full((2, 6144), 3.0)
    layer = SimpleNamespace(is_moe_layer=False)
    layer.aux_hidden_state = MethodType(
        minimax.MiniMaxM3DecoderLayer.aux_hidden_state, layer
    )
    actual = layer.aux_hidden_state((hidden, residual))
    assert reduced == [hidden]
    assert actual.shape == (2, 6144)
    assert torch.all(actual == 9)


def test_minimax_dflash_initial_parallel_constraints_fail_fast():
    from atom.spec_decode.dflash2_contract import validate_dflash2_admission

    draft, target = dflash2_profile_configs("minimax_m31_flash")
    allowed = validate_dflash2_admission(
        draft,
        target,
        7,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )
    assert allowed.profile_id == "minimax_m31_flash"

    for kwargs, message in (
        ({"tensor_parallel_size": 2}, "TP4"),
        ({"enable_expert_parallel": True}, "expert parallel"),
        ({"decode_context_parallel_size": 2}, "decode context parallel"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_dflash2_admission(draft, target, 7, **kwargs)


def test_minimax_mono_refuses_dflash_without_affecting_ordinary_serving(monkeypatch):
    with atom_under_stubs() as load:
        dispatch = load("atom.models.minimax_m3.mono.dispatch")
    monkeypatch.setattr(dispatch, "common_refusals", lambda *_args, **_kwargs: [])

    def config(spec):
        return SimpleNamespace(
            speculative_config=spec,
            tensor_parallel_size=4,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            sequence_parallel_size=1,
            enable_expert_parallel=False,
            enable_dp_attention=False,
            enable_tbo=False,
            enable_tbo_decode=False,
            kv_cache_dtype="fp8",
            index_cache_dtype="fp8",
            kv_cache_block_size=128,
            max_model_len=131072,
        )

    assert dispatch._config_refusal(config(None)) is None
    from atom.spec_decode.block_drafter import DFLASH2_BLOCK_DRAFTER

    dflash = SimpleNamespace(
        block_drafter_profile=DFLASH2_BLOCK_DRAFTER, use_dspark=lambda: False
    )
    assert "DFlash2" in dispatch._config_refusal(config(dflash))


def test_minimax_profile_sizes_topk32_graph_storage_without_embedding_or_head():
    with atom_under_stubs() as load:
        dflash = load("atom.models.dflash2.model")
        selector = load("atom.models.dflash2.selector")

    profile = _profile(dflash.dflash2_contract)
    assert profile.tap_width == 6 * 6144
    assert profile.selector_top_k == 32
    binding = selector.DFlash2SamplingBinding.allocate(
        batch=3,
        length=7,
        top_k=profile.selector_top_k,
        device="cpu",
    )
    assert binding.candidate_ids.shape == (3, 7, 32)
    assert binding.edge_logits.shape == (3, 7, 32)
    assert binding.probabilities.shape == (3, 7, 32)
    assert binding.token_ids.shape == (3, 7)

    names = set(checkpoint_weight_names(profile))
    assert "layers.4.mlp_conv.kernel_projection.weight" in names
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in names)


@pytest.mark.parametrize("length", [1, 3, 7])
def test_minimax_selector_topk32_lattice_matches_reference(length):
    with atom_under_stubs() as load:
        selector = load("atom.models.dflash2.selector")

    torch.manual_seed(length)
    batch, top_k, rank = 2, 32, 8
    candidates = torch.randint(0, 97, (batch, length, top_k))
    unary = torch.randn(batch, length, top_k)
    predecessor = torch.randn(97, rank)
    successor = torch.randn(97, rank)
    hidden = torch.randn(batch, length, rank)
    anchors = torch.tensor([3, 11])

    actual = selector.selector_edge_scores(
        predecessor,
        successor,
        candidates,
        unary,
        hidden,
        anchors,
    )
    predecessor_ids = torch.cat(
        (anchors[:, None, None].expand(-1, 1, top_k), candidates[:, :-1]),
        dim=1,
    )
    expected = unary[:, :, None] + torch.einsum(
        "blpr,blcr->blpc",
        predecessor[predecessor_ids] * hidden[:, :, None],
        successor[candidates],
    )
    assert actual.shape == (batch, length, 32, 32)
    torch.testing.assert_close(actual, expected)


def test_minimax_plugin_one_based_aux_layers_materialize_six_states_and_off_is_plain(
    monkeypatch,
):
    with atom_under_stubs() as load:
        minimax = load("atom.models.minimax_m3.model")
        dflash = load("atom.models.dflash2.model")
        layernorm = load("atom.model_ops.layernorm")

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index
            self.last_output = None

        def forward(self, positions, hidden, residual, capture_aux=False):
            del positions
            rows, width = hidden.shape
            completed_input = hidden if residual is None else hidden + residual
            output = (
                torch.full((rows, width), float(self.index + 1)),
                completed_input,
            )
            self.last_output = output
            return (*output, completed_input.clone()) if capture_aux else output

        def aux_hidden_state(self, output):
            hidden, residual = output
            return hidden + residual

    class FinalNorm(nn.Module):
        def forward(self, hidden, residual):
            completed = hidden + residual
            return completed, completed

    monkeypatch.setattr(
        minimax,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(layernorm, "get_tensor_model_parallel_world_size", lambda: 1)
    validated = []
    monkeypatch.setattr(
        minimax,
        "validate_aux_hidden_state_count",
        lambda captured, configured, start_layer: validated.append(
            (len(captured), configured, start_layer)
        ),
    )
    model = minimax.MiniMaxM3Model.__new__(minimax.MiniMaxM3Model)
    nn.Module.__init__(model)
    model.start_layer = 0
    model.end_layer = 60
    model.layers = nn.ModuleList(Layer(index) for index in range(60))
    model.norm = FinalNorm()
    model.norm_tp_small_block = None
    model.norm_input_reduced = False
    model.aux_hidden_state_layers = ()
    inputs = torch.zeros(2, 4)

    ordinary = minimax.MiniMaxM3Model.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        inputs_embeds=inputs,
    )
    assert isinstance(ordinary, torch.Tensor)

    one_based = (6, 17, 27, 38, 48, 59)
    model.aux_hidden_state_layers = one_based
    final, taps = minimax.MiniMaxM3Model.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        inputs_embeds=inputs,
    )
    assert final.shape == (2, 4)
    assert len(taps) == 6
    for tap, layer in zip(taps, one_based, strict=True):
        assert tap.shape == (2, 4)
        assert torch.all(tap == layer * (layer + 1) / 2)
    assert validated == [(6, one_based, -1)]

    profile = next(
        profile
        for profile in dflash.dflash2_contract.DFLASH2_PROFILES
        if profile.profile_id == "minimax_m31_flash"
    )
    draft = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(draft)
    draft.profile = profile
    native = draft.target_aux_capture_spec(
        profile.target_layer_ids, profile.hidden_size, model.layers
    )
    native_taps = [
        native.extract(model.layers[layer_id].last_output, model.layers[layer_id])
        for layer_id in native.layer_ids
    ]
    for plugin_tap, native_tap in zip(taps, native_taps, strict=True):
        torch.testing.assert_close(plugin_tap, native_tap)

    model.aux_hidden_state_layers = (1, 60)
    _, edge_taps = minimax.MiniMaxM3Model.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        inputs_embeds=inputs,
    )
    assert torch.all(edge_taps[0] == 1)
    assert torch.all(edge_taps[1] == 1830)


def test_minimax_last_pp_stage_owns_the_boundary_its_first_layer_materializes(
    monkeypatch,
):
    with atom_under_stubs() as load:
        minimax = load("atom.models.minimax_m3.model")

    class Layer(nn.Module):
        def forward(self, positions, hidden, residual, capture_aux=False):
            del positions
            output = (hidden, hidden + residual)
            return (*output, residual.clone()) if capture_aux else output

    class FinalNorm(nn.Module):
        def forward(self, hidden, residual):
            return hidden + residual, residual

    monkeypatch.setattr(
        minimax,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=False, is_last_rank=True),
    )
    monkeypatch.setattr(
        minimax,
        "fused_allreduce_gemma_rms_norm",
        lambda h, r, norm, reduced: norm(h, r),
    )
    model = minimax.MiniMaxM3Model.__new__(minimax.MiniMaxM3Model)
    nn.Module.__init__(model)
    # The last of two stages: layer 30 materializes boundary 30 from the
    # stage's input, so boundaries 30, 45 and 60 are this stage's.
    model.start_layer = 30
    model.end_layer = 60
    model.layers = nn.ModuleList(Layer() for _ in range(60))
    model.norm = FinalNorm()
    model.norm_tp_small_block = None
    model.norm_input_reduced = False
    model.aux_hidden_state_layers = (6, 30, 45, 60)
    stage_input = {"hidden_states": torch.ones(2, 4), "residual": torch.ones(2, 4)}

    _, taps = minimax.MiniMaxM3Model.forward(
        model,
        input_ids=torch.zeros(2, dtype=torch.long),
        positions=torch.arange(2),
        intermediate_tensors=stage_input,
    )
    assert len(taps) == 3
    assert torch.all(taps[0] == 1)


def test_minimax_shares_target_embedding_head_and_uses_global_topk32():
    with atom_under_stubs() as load:
        dflash = load("atom.models.dflash2.model")

    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.vocab_size = 64
    model.embed_tokens = model.lm_head = None
    model.candidate_selector = SimpleNamespace(top_k=32)
    embedding = nn.Embedding(64, 8)

    class Head(nn.Module):
        num_embeddings = 64

        def local_logits(self, hidden):
            return hidden[:, :32]

        def global_topk_candidates(self, hidden, top_k):
            local = self.local_logits(hidden)
            full = torch.cat((local, local + 100), dim=-1)
            values, ids = torch.topk(full, top_k, dim=-1)
            return ids, values.float()

        def gather_logits(self, _local):
            raise AssertionError("DFlash must not gather full-vocabulary logits")

    head = Head()
    target = SimpleNamespace(
        model=SimpleNamespace(embed_tokens=embedding),
        lm_head=head,
    )
    model.share_with_target(target, set())
    assert model.embed_tokens is embedding
    assert model.lm_head is head

    ids, logits = model.compute_candidates(torch.arange(64.0).view(2, 32))
    assert ids.shape == logits.shape == (2, 32)
    assert torch.all(ids >= 32)


def _arm_lossless(monkeypatch, model):
    """`DFlash2Lossless.arm` on a bf16 gfx950 engine for ``model``:
    ``(module, armed state or None)``."""
    with atom_under_stubs() as load:
        lossless = load("atom.spec_decode.dflash2_lossless")
        dspark_lossless = load("atom.spec_decode.dspark_lossless")

    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.delenv("ATOM_ENABLE_RELAXED_MTP", raising=False)
    monkeypatch.setattr(dspark_lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(dspark_lossless, "get_pcp_world_size", lambda: 1)
    monkeypatch.setattr(dspark_lossless, "get_gfx_runtime", lambda: "gfx950")
    proposer = SimpleNamespace(
        model=model,
        is_block_drafter=True,
        draft_tokens_per_seq=7,
        mtp_k=7,
        config=SimpleNamespace(
            max_num_seqs=2,
            torch_dtype=torch.bfloat16,
            kv_transfer_config=None,
            enable_rapidserve=False,
            disagg_is_decode=False,
            pipeline_parallel_size=1,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=SimpleNamespace(
            synthetic_acceptance_rates=None,
            block_drafter_profile=SimpleNamespace(draft_block_has_anchor=False),
        ),
        device=torch.device("cpu"),
        metadata_buffers={},
    )
    return lossless, lossless.DFlash2Lossless.arm(proposer)


def test_lossless_arms_a_generic_minimax_draft(monkeypatch):
    class GenericMiniMaxDFlash:
        supports_lossless_draft = True
        candidate_selector = SimpleNamespace(top_k=32)

        def lossless_num_q_candidates(self):
            return 32

        def lossless_draft_unsupported(self, device):
            return None

        def bind_dflash2_sampling(self, binding):
            self.binding = binding

    lossless, state = _arm_lossless(monkeypatch, GenericMiniMaxDFlash())
    assert isinstance(state, lossless.DFlash2Lossless)
    assert state.binding.candidate_ids.shape == (2, 7, 32)


def test_lossless_arms_with_a_selector_submodule(monkeypatch):
    class Selector(torch.nn.Module):
        top_k = 32

    class ModuleDFlash(torch.nn.Module):
        supports_lossless_draft = True

        def __init__(self):
            super().__init__()
            self.candidate_selector = Selector()

        def lossless_num_q_candidates(self):
            return 32

        def lossless_draft_unsupported(self, device):
            return None

        def bind_dflash2_sampling(self, binding):
            self.binding = binding

    lossless, state = _arm_lossless(monkeypatch, ModuleDFlash())
    assert isinstance(state, lossless.DFlash2Lossless)


@pytest.mark.parametrize(
    ("target_dtype", "draft_dtype", "torch_dtype"),
    [
        ("fp4", "bf16", torch.bfloat16),
        ("nvfp4", "bf16", torch.bfloat16),
        ("fp4", "fp8", torch.float8_e4m3fn),
        ("nvfp4", "fp8", torch.float8_e4m3fn),
    ],
)
def test_minimax_dflash_reader_uses_resolved_own_pool_dtype(
    monkeypatch, target_dtype, draft_dtype, torch_dtype
):
    with atom_under_stubs() as load:
        draft_kv = load("atom.spec_decode.draft_kv")

    monkeypatch.setattr(
        draft_kv,
        "kv_cache_torch_dtype",
        lambda value: {"bf16": torch.bfloat16, "fp8": torch.float8_e4m3fn}[value],
    )
    config = SimpleNamespace(
        kv_cache_dtype=target_dtype,
        speculative_config=SimpleNamespace(draft_kv_dtype=draft_dtype),
    )
    assert draft_kv.draft_kv_dtype(config) is torch_dtype
