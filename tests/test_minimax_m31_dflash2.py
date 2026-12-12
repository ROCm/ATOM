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

from tests.dflash2_profile_fixtures import dflash2_profile_configs


def _profile(contract):
    return next(
        value
        for value in contract.DFLASH2_PROFILES
        if value.profile_id == "minimax_m31_flash"
    )


def test_minimax_tap_adapter_delegates_to_exact_target_layer_semantics():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")

    profile = _profile(dflash.dflash2_contract)
    adapter = dflash.dflash2_tap_adapter(profile)
    output = (torch.ones(3, 6144), torch.full((3, 6144), 2.0))
    expected = torch.full((3, 6144), 7.0)
    calls = []

    class MiniMaxLayer:
        @staticmethod
        def aux_hidden_state(observed):
            calls.append(observed)
            return expected

    actual = adapter(output, MiniMaxLayer())
    assert actual is expected
    assert calls == [output]


def test_minimax_native_capture_uses_six_zero_based_post_layer_taps():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")

    profile = _profile(dflash.dflash2_contract)
    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile
    model._tap_adapter = dflash.dflash2_tap_adapter(profile)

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


def test_minimax_tap_adapter_matches_tp_allreduce_plus_residual(monkeypatch):
    with atom_under_stubs() as load:
        minimax = load("atom.models.minimax_m3.model")
        dflash = load("atom.models.qwen38.dflash2")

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
    adapter = dflash.dflash2_tap_adapter(_profile(dflash.dflash2_contract))
    actual = adapter((hidden, residual), layer)
    assert reduced == [hidden]
    assert actual.shape == (2, 6144)
    assert torch.all(actual == 9)


def test_minimax_dflash_initial_parallel_constraints_fail_fast():
    from atom.models.qwen38.dflash2_contract import validate_dflash2_admission

    draft, target = dflash2_profile_configs("minimax_m31_flash")
    allowed = validate_dflash2_admission(
        draft,
        target,
        7,
        tensor_parallel_size=4,
        enable_expert_parallel=False,
        decode_context_parallel_size=1,
    )
    assert allowed.profile.profile_id == "minimax_m31_flash"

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
    dflash = SimpleNamespace(
        use_dflash=lambda: True,
        use_dspark=lambda: False,
    )
    assert "DFlash2" in dispatch._config_refusal(config(dflash))


def test_minimax_profile_sizes_topk32_graph_storage_without_embedding_or_head():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")
        selector = load("atom.models.qwen38.dflash2_selector")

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

    model = dflash.DFlash2Model.__new__(dflash.DFlash2Model)
    nn.Module.__init__(model)
    model.profile = profile
    names = set(model.checkpoint_weight_names())
    assert "layers.4.mlp_conv.kernel_projection.weight" in names
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in names)


@pytest.mark.parametrize("length", [1, 3, 7])
def test_minimax_selector_topk32_lattice_matches_reference(length):
    with atom_under_stubs() as load:
        selector = load("atom.models.qwen38.dflash2_selector")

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
        layernorm = load("atom.model_ops.layernorm")

    class Layer(nn.Module):
        def __init__(self, index):
            super().__init__()
            self.index = index

        def forward(self, positions, hidden, residual, capture_aux=False):
            del positions
            rows, width = hidden.shape
            aux = torch.full((rows, width), float(self.index))
            output = (
                torch.full((rows, width), float(self.index + 1)),
                torch.full((rows, width), float(100 + self.index)),
            )
            return (*output, aux) if capture_aux else output

    class FinalNorm(nn.Module):
        def forward(self, hidden, residual):
            return hidden + residual, None

    monkeypatch.setattr(
        minimax,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    monkeypatch.setattr(layernorm, "get_tensor_model_parallel_world_size", lambda: 1)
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
        assert torch.all(tap == layer)


def test_minimax_shares_target_embedding_head_and_uses_global_topk32():
    with atom_under_stubs() as load:
        dflash = load("atom.models.qwen38.dflash2")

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


def test_lossless_gate_accepts_generic_minimax_profile_capability(monkeypatch):
    with atom_under_stubs() as load:
        lossless = load("atom.spec_decode.dflash2_lossless")

    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.delenv("ATOM_ENABLE_RELAXED_MTP", raising=False)
    monkeypatch.setattr(lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(lossless, "get_pcp_world_size", lambda: 1)

    class GenericMiniMaxDFlash:
        supports_dflash2_lossless = True
        candidate_selector = SimpleNamespace(top_k=32)

        def bind_dflash2_sampling(self, binding):
            self.binding = binding

    proposer = SimpleNamespace(
        model=GenericMiniMaxDFlash(),
        draft_tokens_per_seq=7,
        mtp_k=7,
        config=SimpleNamespace(
            max_num_seqs=2,
            pipeline_parallel_size=1,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=SimpleNamespace(synthetic_acceptance_rates=None),
        device=torch.device("cpu"),
        metadata_buffers={},
    )
    state = lossless.DFlash2Lossless.arm(proposer)
    assert isinstance(state, lossless.DFlash2Lossless)
    assert state.binding.candidate_ids.shape == (2, 7, 32)


def test_lossless_gate_accepts_selector_submodule(monkeypatch):
    with atom_under_stubs() as load:
        lossless = load("atom.spec_decode.dflash2_lossless")

    monkeypatch.setenv("ATOM_SPEC_LOSSLESS_SAMPLING", "1")
    monkeypatch.delenv("ATOM_ENABLE_RELAXED_MTP", raising=False)
    monkeypatch.setattr(lossless, "AITER_TOPK_TOPP_AVAILABLE", True)
    monkeypatch.setattr(lossless, "get_pcp_world_size", lambda: 1)

    class Selector(torch.nn.Module):
        top_k = 32

    class ModuleDFlash(torch.nn.Module):
        supports_dflash2_lossless = True

        def __init__(self):
            super().__init__()
            self.candidate_selector = Selector()

        def bind_dflash2_sampling(self, binding):
            self.binding = binding

    proposer = SimpleNamespace(
        model=ModuleDFlash(),
        draft_tokens_per_seq=7,
        mtp_k=7,
        config=SimpleNamespace(
            max_num_seqs=2,
            pipeline_parallel_size=1,
            enable_mixed_prefill_decode=False,
        ),
        speculative_config=SimpleNamespace(synthetic_acceptance_rates=None),
        device=torch.device("cpu"),
        metadata_buffers={},
    )
    assert isinstance(lossless.DFlash2Lossless.arm(proposer), lossless.DFlash2Lossless)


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


@pytest.mark.parametrize("width", [1, 3, 7])
@pytest.mark.parametrize("draft_kv_dtype", ["bf16", "fp8"])
def test_tp4_lifecycle_matrix_never_omits_width_or_draft_dtype(width, draft_kv_dtype):
    from tests.plugin.test_vllm_minimax_m31_dflash2_tp4_integration import (
        accepted_values,
        speculative_config,
    )

    assert accepted_values(width) == (*map(str, range(width + 1)), "real")
    for accepted in accepted_values(width):
        config = speculative_config(width, draft_kv_dtype, accepted, "draft")
        assert config["num_speculative_tokens"] == width
        assert config["kv_cache_dtype"] == (
            "bfloat16" if draft_kv_dtype == "bf16" else "fp8"
        )
        if accepted == "real":
            assert "synthetic_acceptance_length" not in config
        else:
            assert config["synthetic_acceptance_length"] == int(accepted) + 1


@pytest.mark.parametrize(
    ("tp", "ep", "dcp", "mono", "message"),
    [
        (2, False, 1, False, "TP4"),
        (4, True, 1, False, "expert parallel"),
        (4, False, 2, False, "decode context parallel"),
        (4, False, 1, True, "Mono"),
    ],
)
def test_tp4_lifecycle_deployment_contract_refuses_unsafe_modes(
    tp, ep, dcp, mono, message
):
    from tests.plugin.test_vllm_minimax_m31_dflash2_tp4_integration import (
        validate_deployment,
    )

    with pytest.raises(ValueError, match=message):
        validate_deployment(tp=tp, ep=ep, dcp=dcp, mono=mono)
    assert validate_deployment(tp=4, ep=False, dcp=1, mono=False) is None


def test_forced_lifecycle_launcher_preserves_target_greedy_ids():
    from tests.plugin.dflash2_target_preserving_launcher import (
        target_preserving_rejection_sample,
    )

    seen = []

    def original(draft_token_ids, *args, **kwargs):
        seen.append(draft_token_ids.clone())
        return draft_token_ids

    draft = torch.tensor([9, 8, 7], dtype=torch.int32)
    target_logits = torch.tensor([[0.0, 4.0, 1.0], [5.0, 0.0, 1.0], [0.0, 2.0, 6.0]])
    actual = target_preserving_rejection_sample(
        original,
        draft,
        object(),
        object(),
        object(),
        object(),
        target_logits,
        object(),
        object(),
        synthetic_mode=True,
    )
    assert actual.tolist() == [1, 0, 2]
    assert draft.tolist() == [9, 8, 7]

    target_preserving_rejection_sample(
        original,
        draft,
        object(),
        object(),
        object(),
        object(),
        target_logits,
        object(),
        object(),
        synthetic_mode=False,
    )
    assert seen[-1].tolist() == [9, 8, 7]
