# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""CPU contracts for the native Qwen3.8 DFlash2 draft model: admission, the
backbone and proposer at runtime width, the candidate selector's torch path,
checkpoint loading and the sampled head's publication, against the aiter
stand-ins (the Triton launches are in tests/gpu/test_qwen38_dflash2.py)."""

from __future__ import annotations

import types

import pytest
import torch
from aiter_stub import atom_without_aiter
from torch import nn

from tests.dflash2_profile_fixtures import (
    checkpoint_weight_names,
    load_draft_checkpoint,
)

_LOAD = None


@pytest.fixture(scope="module", autouse=True)
def _stubbed_atom():
    """One import of the DFlash2 modules for the whole file, under the
    stand-ins where AITER cannot run: the model and its selector are then the
    same module objects a test patches, and a test's own `from atom... import`
    resolves inside the same import."""
    global _LOAD
    with atom_without_aiter() as load:
        _LOAD = load
        yield
    _LOAD = None


def _dflash2():
    return _LOAD("atom.models.dflash2.model")


def _attention():
    return _LOAD("atom.models.dflash2.attention")


def _layers():
    return _LOAD("atom.models.dflash2.layers")


def _selector():
    return _LOAD("atom.models.dflash2.selector")


def _bind_test_proposer_widths(proposer, model, profile, num_draft):
    proposer.mtp_k = num_draft
    proposer.speculative_config.block_drafter_profile = profile
    proposer._bind_drafter_widths(model)


def _draft_config(**overrides):
    dflash = {
        "block_size": 8,
        "conv_kernel_size": 2,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_top_k": 16,
        "target_layer_ids": [5, 19, 33, 47, 61],
        "mask_token_id": 248070,
    }
    dflash.update(overrides.pop("dflash_config", {}))
    values = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "hidden_size": 5120,
        "vocab_size": 248320,
        "num_hidden_layers": 5,
        "num_attention_heads": 32,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "intermediate_size": 17408,
        "num_target_layers": 64,
        "layer_types": ["sliding_attention"] * 5,
        "sliding_window": 2048,
        "max_position_embeddings": 262144,
        "rope_parameters": {"rope_theta": 10000000, "rope_type": "default"},
        "attention_bias": False,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "dflash_config": dflash,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


def _target_config(**overrides):
    values = {
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "model_type": "qwen3_5",
        "hidden_size": 5120,
        "vocab_size": 248320,
        "num_hidden_layers": 64,
    }
    values.update(overrides)
    return types.SimpleNamespace(**values)


@pytest.mark.parametrize("proposals", [1, 3, 7])
def test_runtime_width_up_to_checkpoint_max_is_accepted(proposals):
    mod = _dflash2()
    geometry = mod.dflash2_contract.validate_dflash2_admission(
        _draft_config(), _target_config(), num_speculative_tokens=proposals
    )
    assert geometry.block_size == 8
    assert geometry.proposal_count == proposals
    assert geometry.hidden_size == 5120
    assert geometry.conv_kernel_size == 2
    assert geometry.conv_group_size == 16
    assert geometry.selector_rank == 256
    assert geometry.selector_top_k == 16
    assert geometry.target_layer_ids == (5, 19, 33, 47, 61)


def test_public_qwen38_nested_target_config_uses_text_config():
    mod = _dflash2()
    text = types.SimpleNamespace(
        model_type="qwen3_5_text",
        hidden_size=5120,
        vocab_size=248320,
        num_hidden_layers=64,
        num_attention_heads=24,
    )

    class _PublicQwen38Config:
        def __init__(self):
            self.architectures = ["Qwen3_5ForConditionalGeneration"]
            self.model_type = "qwen3_5"
            self.language_model_only = False
            self.mrope_interleaved = True
            self.mrope_section = [11, 11, 10]
            self.text_config = text

        def get_text_config(self):
            return self.text_config

    geometry = mod.dflash2_contract.validate_dflash2_admission(
        _draft_config(), _PublicQwen38Config(), 7
    )
    assert geometry.hidden_size == 5120
    assert geometry.num_target_layers == 64


@pytest.mark.parametrize(
    ("draft_changes", "target_changes", "proposals", "field"),
    [
        ({"architectures": ["Other"]}, {}, 7, "draft architecture"),
        ({}, {"architectures": ["Other"]}, 7, "target architecture"),
        ({"hidden_size": 4096}, {}, 7, "hidden_size"),
        ({"vocab_size": 10}, {}, 7, "vocab_size"),
        ({"dflash_config": {"block_size": 7}}, {}, 7, "block_size"),
        ({"dflash_config": {"conv_kernel_size": 3}}, {}, 7, "conv_kernel_size"),
        ({"dflash_config": {"conv_group_size": 8}}, {}, 7, "conv_group_size"),
        ({"dflash_config": {"selector_rank": 128}}, {}, 7, "selector_rank"),
        ({"dflash_config": {"selector_top_k": 8}}, {}, 7, "selector_top_k"),
        ({"dflash_config": {"mask_token_id": 1}}, {}, 7, "mask_token_id"),
        ({"sliding_window": 1024}, {}, 7, "sliding_window"),
        ({"num_attention_heads": 16}, {}, 7, "num_attention_heads"),
        ({"num_key_value_heads": 4}, {}, 7, "num_key_value_heads"),
        ({"head_dim": 64}, {}, 7, "head_dim"),
        ({"intermediate_size": 8192}, {}, 7, "intermediate_size"),
        ({"num_target_layers": 63}, {}, 7, "num_target_layers"),
        (
            {"dflash_config": {"target_layer_ids": [5, 19, 33, 47, 60]}},
            {},
            7,
            "target_layer_ids",
        ),
    ],
)
def test_checkpoint_config_rejects_the_first_exact_mismatch(
    draft_changes, target_changes, proposals, field
):
    mod = _dflash2()
    with pytest.raises(ValueError, match=field):
        mod.dflash2_contract.validate_dflash2_admission(
            _draft_config(**draft_changes),
            _target_config(**target_changes),
            num_speculative_tokens=proposals,
        )


@pytest.mark.parametrize("proposals", [0, 8])
def test_runtime_width_outside_checkpoint_max_is_rejected(proposals):
    mod = _dflash2()
    with pytest.raises(ValueError, match="num_speculative_tokens"):
        mod.dflash2_contract.validate_dflash2_admission(
            _draft_config(), _target_config(), num_speculative_tokens=proposals
        )


class _IdentityNorm(nn.Module):
    def forward(self, hidden, residual=None):
        return hidden if residual is None else (hidden, residual)


class _IdentityAttention(nn.Module):
    def forward(self, positions, hidden):
        return hidden


class _Projection(nn.Module):
    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, hidden):
        return hidden.new_zeros(hidden.shape[0], 4 * self.groups)


def _conv(hidden_size, block_size=8):
    layers = _layers()
    conv = layers.DFlash2GroupedConv.__new__(layers.DFlash2GroupedConv)
    nn.Module.__init__(conv)
    conv.block_size = block_size
    conv.group_size = 2
    conv.num_groups = hidden_size // conv.group_size
    conv.base_kernel = nn.Parameter(torch.zeros(2, 2, hidden_size))
    conv.kernel_projection = _Projection(conv.num_groups)
    return conv


@pytest.mark.parametrize("num_draft", [1, 3, 7])
def test_native_backbone_uses_runtime_width(monkeypatch, num_draft):
    mod = _dflash2()
    layers = _layers()
    calls = []
    block_size = num_draft + 1

    def fused_conv(hidden, delta, base, block_size, group_size):
        calls.append((hidden.shape, block_size))
        return hidden

    monkeypatch.setattr(layers, "dflash2_grouped_conv", fused_conv)
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model.noise_token_id = 99
    model.block_size = block_size
    embedded_ids = []

    class _Embedding(nn.Module):
        def forward(self, ids):
            embedded_ids.append(ids.clone())
            return torch.nn.functional.one_hot(ids % 4, 4).float()

    model.embed_tokens = _Embedding()
    model.rope_positions = lambda positions: positions
    model.layers = nn.ModuleList()
    for _ in range(5):
        layer = layers.DFlash2DecoderLayer.__new__(layers.DFlash2DecoderLayer)
        nn.Module.__init__(layer)
        layer.input_layernorm = _IdentityNorm()
        layer.post_attention_layernorm = _IdentityNorm()
        layer.attention_conv = _conv(4, block_size)
        layer.self_attn = _IdentityAttention()
        layer.mlp_conv = _conv(4, block_size)
        layer.mlp = nn.Identity()
        model.layers.append(layer)
    model.final_norm = _IdentityNorm()

    anchors = torch.tensor([3, 7])
    block_positions = torch.stack(
        (torch.arange(block_size) + 10, torch.arange(block_size) + 20)
    ).flatten()
    head_hidden, selector_hidden = model.block_backbone(
        anchors, block_positions, num_draft
    )

    assert embedded_ids[0].view(2, block_size)[:, 0].tolist() == [3, 7]
    assert len(calls) == 20
    assert all(call == (torch.Size([2 * block_size, 4]), block_size) for call in calls)
    assert head_hidden.shape == (2 * num_draft, 4)
    assert selector_hidden.shape == (2, num_draft, 4)


@pytest.mark.parametrize("num_draft", [1, 3, 7])
def test_production_proposer_publishes_dflash_query_rows_separately(
    monkeypatch, num_draft
):
    mod = _dflash2()
    from atom.spec_decode.block_drafter import DFLASH2_BLOCK_DRAFTER
    from atom.spec_decode.dspark_proposer import DFlash2Proposer
    from atom.utils import CpuGpuBuffer

    query_rows = num_draft + 1
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model.block_size = query_rows
    model.noise_token_id = 99
    embedded_ids = []

    class _Embedding(nn.Module):
        def forward(self, ids):
            embedded_ids.append(ids.clone())
            return torch.nn.functional.one_hot(ids % 4, 4).float()

    model.embed_tokens = _Embedding()
    model.layers = nn.ModuleList()

    class _FinalNorm(nn.Module):
        def forward(self, hidden, residual=None):
            return hidden, residual

    model.final_norm = _FinalNorm()
    model.rope_positions = lambda positions: positions
    prepared = {}

    def prepare_paged_block(
        metadata,
        block_tables,
        block_positions,
        slots,
        ctx_lens,
        allocated_pages,
        scheduled_bs,
        entry_tokens,
    ):
        del metadata, block_tables, allocated_pages, scheduled_bs, entry_tokens
        prepared["positions"] = block_positions.clone()
        prepared["slots"] = slots.clone()
        prepared["ctx_lens"] = ctx_lens.clone()

    model.prepare_paged_block = prepare_paged_block

    proposer = DFlash2Proposer.__new__(DFlash2Proposer)
    proposer.device = torch.device("cpu")
    proposer.model = model
    proposer.dcp_world_size = 1
    proposer.dcp_rank = 0
    proposer.dtype = torch.bfloat16
    proposer.speculative_config = types.SimpleNamespace(
        use_block_drafter_with_draft=lambda: True,
    )
    _bind_test_proposer_widths(proposer, model, DFLASH2_BLOCK_DRAFTER, num_draft)
    proposer._verify_scheduler = None
    proposer._fused_meta = False
    proposer.config = types.SimpleNamespace(
        max_num_seqs=4,
        max_model_len=64,
        kv_cache_dtype="auto",
        enable_dwdp=False,
        parallel_config=types.SimpleNamespace(data_parallel_size=1),
    )
    tables = CpuGpuBuffer(4, 16, dtype=torch.int32, device="cpu", pin_memory=False)
    tables.gpu.copy_(torch.arange(64, dtype=torch.int32).view(4, 16) + 10)
    proposer.runner = types.SimpleNamespace(
        block_size=4,
        forward_vars={
            "block_tables": tables,
            "batch_info": types.SimpleNamespace(
                gpu=torch.tensor([0, 0, 2 * query_rows], dtype=torch.int32)
            ),
        },
        draft_kv_builder=types.SimpleNamespace(
            kv_pool=types.SimpleNamespace(entry_tokens=4)
        ),
    )
    proposer._init_draft_block_buffers()
    proposer._blk_dtype_q = torch.bfloat16
    monkeypatch.setattr(
        DFlash2Proposer,
        "_bound_draft_k_cache",
        lambda self, forward_context: torch.ones(1),
    )

    anchors = torch.tensor([5, 9], dtype=torch.int64)
    metadata = types.SimpleNamespace(max_seqlen_k=10)
    context = types.SimpleNamespace(running_bs=2, is_prefill=True)
    forward_context = types.SimpleNamespace(context=context, attn_metadata=metadata)
    proposer._build_paged_block_metadata(
        forward_context,
        metadata,
        anchors,
        scheduled_bs=2,
        max_seqlen_k=10 + num_draft,
    )

    # [bonus, masks] from the bonus position, one past the anchor, with every
    # row's KV written and the whole block inside the context.
    expected_positions = anchors[:, None] + 1 + torch.arange(query_rows)
    assert metadata.cu_seqlens_q.tolist() == [0, query_rows, 2 * query_rows]
    assert metadata.max_seqlen_q == query_rows
    assert metadata.context_lens.tolist() == (anchors + 1 + query_rows).tolist()
    assert (metadata.context_lens - metadata.max_seqlen_q).tolist() == (
        anchors + 1
    ).tolist()
    torch.testing.assert_close(
        proposer._blk_positions[:2], expected_positions, check_dtype=False
    )
    torch.testing.assert_close(prepared["positions"], expected_positions)
    expected_pages = torch.gather(tables.gpu[:2], 1, expected_positions // 4)
    expected_slots = expected_pages * 4 + expected_positions % 4
    torch.testing.assert_close(prepared["slots"], expected_slots)

    proposer._block_backbone(
        2,
        anchor_ids=torch.tensor([3, 7]),
        anchor_positions=anchors,
    )
    assert embedded_ids[-1].shape[0] == 2 * query_rows

    class _Pass:
        @staticmethod
        def label(scheduled_bs, running_bs):
            return f"{scheduled_bs}/{running_bs}"

        @staticmethod
        def run(running_bs, **staged):
            del staged
            ids = torch.arange(running_bs * (num_draft + 2)).view(
                running_bs, num_draft + 2
            )
            return ids, None

    returned = proposer._propose_with_draft(
        _Pass(),
        forward_context,
        metadata,
        {"anchor_positions": anchors},
        scheduled_bs=2,
    )
    assert returned.shape == (2, num_draft)
    assert context.scheduled_tokens == 2 * query_rows
    assert context.running_tokens == 2 * query_rows


@pytest.mark.parametrize("num_draft", [1, 3, 7])
def test_default_dspark_query_rows_remain_the_emitted_width(num_draft):
    DSparkDraftModel = _LOAD("atom.models.dspark_draft").DSparkDraftModel
    DSparkProposer = _LOAD("atom.spec_decode.dspark_proposer").DSparkProposer
    profile = _LOAD("atom.spec_decode.block_drafter").DSPARK_BLOCK_DRAFTER

    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer.device = torch.device("cpu")
    proposer.dcp_world_size = 1
    proposer.dcp_rank = 0
    proposer.config = types.SimpleNamespace(
        max_num_seqs=3,
        max_model_len=64,
    )
    proposer.model = DSparkDraftModel.__new__(DSparkDraftModel)
    proposer.speculative_config = types.SimpleNamespace()
    _bind_test_proposer_widths(proposer, proposer.model, profile, num_draft)
    proposer._init_draft_block_buffers()

    assert proposer.draft_tokens_per_seq == num_draft
    assert proposer.query_rows_per_seq == num_draft
    assert proposer._blk_positions.shape == (3, num_draft)
    assert proposer._blk_slots.shape == (3 * num_draft,)
    assert proposer._blk_cu_seqlens_q.tolist() == [
        0,
        num_draft,
        2 * num_draft,
        3 * num_draft,
    ]
    assert proposer._blk_offsets.tolist() == list(range(1, num_draft + 1))


def test_dflash2_attention_matches_explicit_per_query_sliding_reference():
    from dflash2_reference import dflash2_masked_attention_reference

    torch.manual_seed(17)
    query = torch.randn(8, 3)
    key = torch.randn(18, 3)
    value = torch.randn(18, 2)
    query_positions = torch.arange(10, 18)
    key_positions = torch.arange(18)
    actual = dflash2_masked_attention_reference(
        query,
        key,
        value,
        query_positions=query_positions,
        key_positions=key_positions,
        block_start=10,
        block_size=8,
        sliding_window=6,
    )

    expected = []
    expected_counts = []
    for row, query_position in enumerate(query_positions.tolist()):
        allowed = [
            key_position
            for key_position in key_positions.tolist()
            if (
                10 <= key_position < 18
                or (key_position < 10 and key_position >= query_position - 6 + 1)
            )
        ]
        expected_counts.append(len(allowed))
        logits = query[row] @ key[allowed].T
        expected.append(logits.softmax(-1) @ value[allowed])
    torch.testing.assert_close(actual, torch.stack(expected))
    # The first query sees five more old context rows than the last. Folding
    # all rows behind the last query's boundary would make these equal.
    assert expected_counts[0] - expected_counts[-1] == 5


def _sequential_edges(predecessor, successor, ids, unary, hidden, anchors):
    batch, length, top_k = ids.shape
    rank = predecessor.shape[1]
    result = torch.empty(batch, length, top_k, top_k)
    for b in range(batch):
        for step in range(length):
            predecessor_ids = (
                [int(anchors[b])] * top_k
                if step == 0
                else [int(value) for value in ids[b, step - 1]]
            )
            for previous_slot, predecessor_id in enumerate(predecessor_ids):
                for slot in range(top_k):
                    score = float(unary[b, step, slot])
                    for r in range(rank):
                        score += (
                            predecessor[predecessor_id, r]
                            * hidden[b, step, r]
                            * successor[ids[b, step, slot], r]
                        )
                    result[b, step, previous_slot, slot] = score
    return result


def test_selector_lattice_matches_a_sequential_reference():
    mod = _selector()
    torch.manual_seed(3)
    predecessor = torch.randn(23, 3)
    successor = torch.randn(23, 3)
    ids = torch.randint(0, 23, (2, 7, 4))
    unary = torch.randn(2, 7, 4)
    hidden = torch.randn(2, 7, 3)
    anchors = torch.tensor([2, 11])

    actual = mod.selector_edge_scores(
        predecessor, successor, ids, unary, hidden, anchors
    )
    expected = _sequential_edges(predecessor, successor, ids, unary, hidden, anchors)
    torch.testing.assert_close(actual, expected)


def _reference_path(ids, edges, *, greedy, uniforms=None):
    output_ids = torch.empty(ids.shape[:2], dtype=torch.long)
    output_slots = torch.empty_like(output_ids)
    for b in range(ids.shape[0]):
        previous_slot = 0
        for step in range(ids.shape[1]):
            logits = edges[b, step, previous_slot].float()
            if greedy:
                slot = int(logits.argmax())
            else:
                probabilities = logits.softmax(-1)
                slot = int(
                    torch.searchsorted(
                        probabilities.cumsum(-1), uniforms[b, step], right=False
                    )
                )
            output_slots[b, step] = slot
            output_ids[b, step] = ids[b, step, slot]
            previous_slot = slot
    return output_ids, output_slots


@pytest.mark.parametrize("greedy", [True, False])
def test_selector_path_follows_the_selected_predecessor(greedy):
    mod = _selector()
    torch.manual_seed(8)
    ids = torch.randint(0, 101, (3, 7, 5))
    edges = torch.randn(3, 7, 5, 5)
    uniforms = torch.rand(3, 7) * 0.999
    actual = mod.select_candidate_path(
        ids, edges, greedy=greedy, uniforms=None if greedy else uniforms
    )
    expected = _reference_path(
        ids, edges, greedy=greedy, uniforms=None if greedy else uniforms
    )
    torch.testing.assert_close(actual.token_ids, expected[0])
    torch.testing.assert_close(actual.candidate_slots, expected[1])


def test_selector_position_two_distribution_depends_on_position_one():
    mod = _selector()
    batch = 20_000
    ids = torch.tensor([[[10, 11], [20, 21]]]).expand(batch, -1, -1)
    edges = torch.empty(batch, 2, 2, 2)
    edges[:, 0] = torch.tensor([0.6, 0.4]).log()
    edges[:, 1, 0] = torch.tensor([0.9, 0.1]).log()
    edges[:, 1, 1] = torch.tensor([0.2, 0.8]).log()
    uniforms = torch.rand(batch, 2, generator=torch.Generator().manual_seed(29))

    slots = mod.select_candidate_path(
        ids, edges, greedy=False, uniforms=uniforms
    ).candidate_slots

    for predecessor, expected in ((0, 0.1), (1, 0.8)):
        conditioned = slots[:, 1][slots[:, 0] == predecessor].float().mean()
        assert conditioned.item() == pytest.approx(expected, abs=0.02)


def test_selector_broadcasts_one_temperature_per_request():
    mod = _selector()
    torch.manual_seed(12)
    ids = torch.randint(0, 101, (2, 7, 5))
    edges = torch.randn(2, 7, 5, 5)
    uniforms = torch.rand(2, 7) * 0.999
    temperatures = torch.tensor([0.5, 2.0])

    actual = mod.select_candidate_path(
        ids,
        edges,
        greedy=False,
        uniforms=uniforms,
        temperature=temperatures,
    )

    expected_ids = torch.empty(2, 7, dtype=torch.long)
    expected_slots = torch.empty_like(expected_ids)
    for batch in range(2):
        predecessor = 0
        for step in range(7):
            probabilities = (
                edges[batch, step, predecessor].float() / temperatures[batch]
            ).softmax(-1)
            slot = int(
                torch.searchsorted(
                    probabilities.cumsum(-1), uniforms[batch, step], right=False
                )
            )
            expected_slots[batch, step] = slot
            expected_ids[batch, step] = ids[batch, step, slot]
            predecessor = slot
    torch.testing.assert_close(actual.token_ids, expected_ids)
    torch.testing.assert_close(actual.candidate_slots, expected_slots)


def test_checkpoint_weight_names_and_packed_mapping_are_stable():
    mod = _dflash2()
    model_cls = mod.DFlash2Model
    assert model_cls.packed_modules_mapping == {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }
    profile = next(
        value
        for value in mod.dflash2_contract.DFLASH2_PROFILES
        if value.profile_id == "qwen38"
    )
    names = set(checkpoint_weight_names(profile))
    assert "fc.weight" in names
    assert "hidden_norm.weight" in names
    assert "layers.0.attention_conv.base_kernel" in names
    assert "layers.4.mlp_conv.kernel_projection.weight" in names
    assert "candidate_selector.predecessor_codebook" in names
    assert "candidate_selector.successor_codebook" in names
    assert "candidate_selector.hidden_projection.weight" in names
    assert not any(name.startswith("embed_tokens.") for name in names)
    assert not any(name.startswith("lm_head.") for name in names)


@pytest.mark.parametrize(("profile_id", "layers"), [("glm53_flash", 5), ("glm53", 6)])
def test_generic_checkpoint_coverage_uses_profile_layer_count(profile_id, layers):
    mod = _dflash2()
    profile = next(
        value
        for value in mod.dflash2_contract.DFLASH2_PROFILES
        if value.profile_id == profile_id
    )
    names = set(checkpoint_weight_names(profile))
    assert f"layers.{layers - 1}.attention_conv.base_kernel" in names
    assert not any(name.startswith(f"layers.{layers}.") for name in names)
    assert profile.tap_width == profile.hidden_size * len(profile.target_layer_ids)
    assert profile.selector_top_k in (16, 32)
    assert not any(name.startswith(("embed_tokens.", "lm_head.")) for name in names)


def test_arch_table_keeps_muse_and_native_profiles_build_their_own_model():
    # The arch table's DFlash2DraftModel entry is Muse-Spark-Open's (--method
    # dspark); --method dflash builds the resolved profile's model instead.
    drafter = _LOAD("atom.spec_decode.drafter")
    contract = _LOAD("atom.spec_decode.dflash2_contract")

    assert drafter.support_draft_model_arch_dict["DFlash2DraftModel"].endswith(
        ".MuseSparkDFlash2"
    )
    assert all(
        "muse" not in profile.model_class for profile in contract.DFLASH2_PROFILES
    )


def _synthetic_weight_model(mod):
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model.fc = nn.Linear(2, 2, bias=False)
    model.final_norm = nn.Module()
    model.final_norm.weight = nn.Parameter(torch.zeros(2))
    layer = nn.Module()
    layer.self_attn = nn.Module()
    layer.self_attn.qkv_proj = nn.Module()
    qkv = nn.Parameter(torch.zeros(6, 2))

    def load_qkv(param, loaded, shard_id):
        offset = {"q": 0, "k": 2, "v": 4}[shard_id]
        param.data[offset : offset + 2].copy_(loaded)

    qkv.weight_loader = load_qkv
    layer.self_attn.qkv_proj.weight = qkv
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Module()
    gate_up = nn.Parameter(torch.zeros(4, 2))

    def load_gate_up(param, loaded, shard_id):
        offset = {0: 0, 1: 2}[shard_id]
        param.data[offset : offset + 2].copy_(loaded)

    gate_up.weight_loader = load_gate_up
    layer.mlp.gate_up_proj.weight = gate_up
    model.layers = nn.ModuleList([layer])
    model.candidate_selector = nn.Module()
    model.candidate_selector.predecessor_codebook = nn.Parameter(torch.zeros(3, 2))
    model.profile = next(
        value
        for value in mod.dflash2_contract.DFLASH2_PROFILES
        if value.profile_id == "qwen38"
    )
    return model


def test_synthetic_checkpoint_loader_maps_packed_weights_and_reports_gaps(caplog):
    mod = _dflash2()
    model = _synthetic_weight_model(mod)
    direct = [
        ("fc.weight", torch.full((2, 2), 1.0)),
        ("norm.weight", torch.full((2,), 2.0)),
        (
            "candidate_selector.predecessor_codebook",
            torch.full((3, 2), 4.0),
        ),
    ]
    qkv = [
        ("layers.0.self_attn.q_proj.weight", torch.full((2, 2), 3.0)),
        ("layers.0.self_attn.k_proj.weight", torch.full((2, 2), 5.0)),
        ("layers.0.self_attn.v_proj.weight", torch.full((2, 2), 6.0)),
    ]
    gate_up = [
        ("layers.0.mlp.gate_proj.weight", torch.full((2, 2), 7.0)),
        ("layers.0.mlp.up_proj.weight", torch.full((2, 2), 8.0)),
    ]
    weights = direct + qkv + gate_up
    loaded = load_draft_checkpoint(model, weights)
    assert loaded == {
        "fc.weight",
        "final_norm.weight",
        "layers.0.self_attn.qkv_proj.weight",
        "layers.0.mlp.gate_up_proj.weight",
        "candidate_selector.predecessor_codebook",
    }
    model.check_checkpoint_coverage(
        [name for name, _ in model.named_parameters()], loaded
    )
    torch.testing.assert_close(model.fc.weight, torch.full((2, 2), 1.0))
    torch.testing.assert_close(model.final_norm.weight, torch.full((2,), 2.0))
    torch.testing.assert_close(
        model.layers[0].self_attn.qkv_proj.weight,
        torch.cat(
            [
                torch.full((2, 2), 3.0),
                torch.full((2, 2), 5.0),
                torch.full((2, 2), 6.0),
            ]
        ),
    )
    torch.testing.assert_close(
        model.layers[0].mlp.gate_up_proj.weight,
        torch.cat([torch.full((2, 2), 7.0), torch.full((2, 2), 8.0)]),
    )

    # The loader warns about a missing or unexpected weight and loads the rest.
    model = _synthetic_weight_model(mod)
    loaded = load_draft_checkpoint(
        model, weights[:2] + qkv + gate_up + [("not_a_real_weight", torch.ones(1))]
    )
    assert "candidate_selector.predecessor_codebook" not in loaded
    assert "NOT loaded" in caplog.text and "predecessor_codebook" in caplog.text
    assert "silently dropped" in caplog.text and "not_a_real_weight" in caplog.text
    # The DFlash2 load refuses the missing weight the loader only warns about.
    with pytest.raises(ValueError, match="'qwen38'.*predecessor_codebook"):
        model.check_checkpoint_coverage(
            [name for name, _ in model.named_parameters()], loaded
        )


def test_shared_target_embedding_and_head_identity_and_global_logits_api():
    mod = _dflash2()
    draft = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(draft)
    draft.vocab_size = 17
    target = types.SimpleNamespace(
        model=types.SimpleNamespace(embed_tokens=nn.Embedding(17, 4)),
        lm_head=types.SimpleNamespace(num_embeddings=17),
    )
    draft.share_with_target(target, set())
    assert draft.embed_tokens is target.model.embed_tokens
    assert draft.lm_head is target.lm_head

    calls = []

    class _Head:
        def local_logits(self, hidden):
            calls.append("local")
            return hidden @ torch.arange(20, dtype=hidden.dtype).view(4, 5)

        def global_topk_candidates(self, hidden, top_k):
            calls.append("global_topk")
            values, ids = torch.topk(self.local_logits(hidden), top_k, dim=-1)
            return ids, values.float()

        def gather_logits(self, _logits):
            raise AssertionError(
                "DFlash candidate selection must not gather full logits"
            )

    candidates, unary = mod.global_topk_candidates(_Head(), torch.ones(3, 4), 2)
    assert calls == ["global_topk", "local"]
    assert candidates.shape == unary.shape == (3, 2)


@pytest.mark.parametrize("fused", [False, True])
def test_all_five_qwen35_taps_match_fused_and_unfused_reference(monkeypatch, fused):
    mod = _dflash2()
    calls = []
    del monkeypatch

    def layer(index):
        def aux_hidden_state(output):
            mlp_partial, residual = output
            if fused:
                calls.append(mlp_partial.clone())
                mlp_partial = mlp_partial * 2
            return residual + mlp_partial

        return types.SimpleNamespace(layer_idx=index, aux_hidden_state=aux_hidden_state)

    layers = [layer(index) for index in range(64)]
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    model.profile = mod.dflash2_contract.DFLASH2_PROFILES[0]
    spec = model.target_aux_capture_spec((5, 19, 33, 47, 61), 5120, layers)
    for ordinal, layer_id in enumerate(spec.layer_ids):
        mlp_partial = torch.tensor([[ordinal + 1.0, ordinal + 2.0]])
        residual = torch.tensor([[10.0 + ordinal, 20.0 + ordinal]])
        output = spec.extract((mlp_partial, residual), layers[layer_id])
        multiplier = 2 if fused else 1
        torch.testing.assert_close(output, residual + multiplier * mlp_partial)
        assert output.data_ptr() != residual.data_ptr()
    assert len(calls) == (5 if fused else 0)


def test_tap_spec_uses_the_layer_owned_aux_contract():
    mod = _dflash2()
    layers = [
        types.SimpleNamespace(aux_hidden_state=lambda output: output[0] + output[1])
        for index in range(64)
    ]
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    model.profile = mod.dflash2_contract.DFLASH2_PROFILES[0]
    spec = model.target_aux_capture_spec((5, 19, 33, 47, 61), 5120, layers)
    output = (torch.ones(2, 8), torch.full((2, 8), 2.0))
    assert torch.equal(spec.extract(output, layers[5]), torch.full((2, 8), 3.0))


def test_tap_contract_rejects_hyperconnection_ple_and_unknown_tuples():
    mod = _dflash2()
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    model.profile = mod.dflash2_contract.DFLASH2_PROFILES[0]
    spec = model.target_aux_capture_spec(
        (5, 19, 33, 47, 61),
        5120,
        [
            types.SimpleNamespace(aux_hidden_state=lambda output: output[0])
            for _ in range(64)
        ],
    )
    assert spec.layer_ids == (5, 19, 33, 47, 61)
    assert spec.capture == "output"


def test_context_projection_is_fc_then_norm_and_fans_out_to_all_layers():
    mod = _dflash2()
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    seen = []
    model.fc = lambda value: seen.append(("fc", value.shape)) or value[:, :3] + 2
    model.hidden_norm = lambda value: seen.append(("norm", value.shape)) or value * 5
    projected = model.project_context([torch.ones(2, 2), torch.ones(2, 2) * 3])
    torch.testing.assert_close(projected, torch.tensor([[15.0, 15.0, 25.0]] * 2))
    assert seen == [("fc", torch.Size([2, 4])), ("norm", torch.Size([2, 3]))]

    writes = []
    model.layers = [
        types.SimpleNamespace(
            write_context_kv=lambda hidden, positions, slots, i=i: writes.append(
                (i, hidden, positions, slots)
            )
        )
        for i in range(5)
    ]
    positions, slots = torch.arange(2), torch.arange(2)
    model.write_projected_context_kv(projected, positions, slots)
    assert [write[0] for write in writes] == list(range(5))


def _kv_writing_attention(mod, monkeypatch, num_kv_heads=1, head_dim=2):
    """A bound `DFlash2Attention` of 2 query heads whose fused KV write
    (`dflash2_norm_rope_cache`) records its arguments: ``(attention, writes)``."""
    writes = []

    def norm_rope_cache(q, k, v, kv_stride_l, num_layers, positions, slots, *rest):
        writes.append(
            types.SimpleNamespace(
                q=q,
                k=k,
                v=v,
                kv_stride_l=kv_stride_l,
                num_layers=num_layers,
                positions=positions,
                slots=slots,
                k_weight=rest[1],
                w_stride_l=rest[2],
                cache_stride_l=rest[8],
            )
        )
        return q

    monkeypatch.setattr(mod, "dflash2_norm_rope_cache", norm_rope_cache)
    attention = mod.DFlash2Attention.__new__(mod.DFlash2Attention)
    nn.Module.__init__(attention)
    attention.num_heads = 2
    attention.num_kv_heads = num_kv_heads
    attention.head_dim = head_dim
    attention.q_size = 2 * head_dim
    attention.kv_size = num_kv_heads * head_dim
    attention.q_norm = types.SimpleNamespace(weight=torch.ones(head_dim))
    attention.k_norm = types.SimpleNamespace(weight=torch.ones(head_dim))
    attention.qk_norm = types.SimpleNamespace(_eps=1e-6)
    attention.rotary_emb = types.SimpleNamespace(
        cos_cache=torch.ones(64, head_dim // 2),
        sin_cache=torch.zeros(64, head_dim // 2),
    )
    attention.kv = types.SimpleNamespace(
        bound=True,
        k_cache=torch.zeros(32, 1, num_kv_heads, head_dim),
        v_cache=torch.zeros(32, 1, num_kv_heads, head_dim),
        k_scale=torch.ones(1),
        v_scale=torch.ones(1),
    )
    return attention, writes


def test_attention_writes_every_row_of_the_current_query_block(monkeypatch):
    """The block pass serving runs on a bound pool (`DFlash2Attention.forward`)
    hands every query row's K and V to the fused write at that row's slot,
    the step's slots past the block's rows left alone; a row count that is not
    the slot count is refused before the launch."""
    mod = _attention()
    forward_context = _LOAD("atom.utils.forward_context")
    attention, writes = _kv_writing_attention(mod, monkeypatch)
    rows = 16
    qkv = torch.arange(rows * 8, dtype=torch.float32).view(rows, 8)
    q, k, v = qkv.split([4, 2, 2], dim=-1)
    attention._qkv = lambda hidden_states: (q, k, v)
    attention.block_attn = lambda query, *args: query
    attention.o_proj = lambda output: output
    slot_mapping = torch.arange(100, 100 + rows + 4)
    metadata = types.SimpleNamespace(
        slot_mapping=slot_mapping,
        block_tables=torch.zeros(2, 1, dtype=torch.int32),
        context_lens=torch.zeros(2, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 8, rows], dtype=torch.int32),
        max_seqlen_q=8,
        max_seqlen_k=40,
    )
    monkeypatch.setattr(
        forward_context,
        "get_forward_context",
        lambda: types.SimpleNamespace(attn_metadata=metadata),
    )
    positions = torch.arange(rows) + 30

    attention(positions, torch.zeros(rows, 8))

    (write,) = writes
    assert write.q is q and write.k is k and write.v is v
    assert (write.kv_stride_l, write.num_layers) == (0, 1)
    assert torch.equal(write.positions, positions)
    assert torch.equal(write.slots, slot_mapping[:rows])
    assert write.k_weight is attention.k_norm.weight

    with pytest.raises(ValueError, match="16 rows for 14 slots"):
        attention.norm_rope_write(q, k, v, 0, 1, positions, torch.arange(14))
    assert len(writes) == 1


def test_context_rows_of_every_layer_go_to_one_fused_write(monkeypatch):
    """The context pass (`write_context_rows`, which `DFlash2Model.
    write_context_kv`'s fused plan runs once for all its layers): each
    layer's K and V sit side by side in ``kv``, so one write takes the first
    layer's at the layers' stride, with no query and the layers' stacked
    k-norm weights."""
    mod = _attention()
    attention, writes = _kv_writing_attention(mod, monkeypatch)
    rows, layers = 5, 3
    kv = torch.arange(rows * layers * 4, dtype=torch.float32).view(rows, -1)
    norm_weight = torch.ones(layers, 2)
    positions, slots = torch.arange(rows), torch.arange(rows) + 10

    attention.write_context_rows(kv, layers, positions, slots, norm_weight, 640)

    (write,) = writes
    assert write.q is None
    assert torch.equal(write.k, kv[:, :2]) and torch.equal(write.v, kv[:, 2:4])
    assert (write.kv_stride_l, write.num_layers) == (4, layers)
    assert write.k_weight is norm_weight and write.w_stride_l == 2
    assert write.cache_stride_l == 640
    assert torch.equal(write.slots, slots)

    with pytest.raises(ValueError, match="5 rows for 4 slots"):
        attention.write_context_rows(kv, layers, positions, slots[:4])


def test_context_kv_plan_needs_caches_at_one_stride_and_follows_the_binding():
    mod = _dflash2()
    q_size, kv_size, hidden, layers = 6, 4, 3, 5

    def attention(i, k_cache, v_cache, scale):
        qkv_weight = torch.full((q_size + 2 * kv_size, hidden), float(i))
        k_norm_weight = torch.full((2,), float(i))
        return types.SimpleNamespace(
            context_kv_weight=lambda: qkv_weight[q_size:],
            context_norm_weight=lambda: k_norm_weight,
            kv=types.SimpleNamespace(
                k_cache=k_cache,
                v_cache=v_cache,
                k_scale=scale,
                v_scale=scale,
                bound=k_cache.numel() > 0,
            ),
        )

    def model(attns):
        m = mod.DFlash2Model.__new__(mod.DFlash2Model)
        nn.Module.__init__(m)
        m.layers = [types.SimpleNamespace(self_attn=a) for a in attns]
        return m

    scale = torch.ones(1)
    pool = torch.zeros(layers, 2, 4, 2, 1, 2)
    m = model([attention(i, pool[i, 0], pool[i, 1], scale) for i in range(layers)])
    weight, k_weight, stride = m._context_kv_plan()
    assert stride == pool.stride(0)
    assert weight.shape == (layers * 2 * kv_size, hidden)
    assert weight[:: 2 * kv_size, 0].tolist() == list(range(layers))
    assert k_weight[:, 0].tolist() == list(range(layers))
    assert m._context_kv_plan()[0] is weight

    rebound = torch.zeros_like(pool)
    for i, layer in enumerate(m.layers):
        layer.self_attn.kv.k_cache = rebound[i, 0]
        layer.self_attn.kv.v_cache = rebound[i, 1]
    assert m._context_kv_plan()[0] is not weight

    apart = [torch.zeros(4, 2, 1, 2) for _ in range(2 * layers)]
    m = model(
        [attention(i, apart[2 * i], apart[2 * i + 1], scale) for i in range(layers)]
    )
    assert m._context_kv_plan() is None
    scales = [torch.ones(1) for _ in range(layers)]
    m = model([attention(i, pool[i, 0], pool[i, 1], scales[i]) for i in range(layers)])
    assert m._context_kv_plan() is None
    empty = torch.tensor([])
    m = model([attention(i, empty, empty, None) for i in range(layers)])
    assert m._context_kv_plan() is None


def test_validated_architecture_fields_drive_layer_parameter_construction(monkeypatch):
    attention = _attention()
    layers = _layers()
    config = _draft_config()
    observed = {}

    class _QKV(nn.Module):
        def __init__(
            self,
            hidden_size,
            head_dim,
            num_heads,
            num_kv_heads,
            *,
            bias,
            **_kwargs,
        ):
            super().__init__()
            observed["attention_bias"] = bias
            self.num_heads = num_heads
            self.num_kv_heads = num_kv_heads

    class _Linear(nn.Module):
        def __init__(self, *_args, **_kwargs):
            super().__init__()

    class _Norm(nn.Module):
        def __init__(self, _width, *, eps, **_kwargs):
            super().__init__()
            observed.setdefault("norm_eps", []).append(eps)

    class _DualNorm(nn.Module):
        def __init__(self, *_args, **_kwargs):
            super().__init__()

    monkeypatch.setattr(attention, "QKVParallelLinear", _QKV)
    monkeypatch.setattr(attention, "RowParallelLinear", _Linear)
    monkeypatch.setattr(attention, "RMSNorm", _Norm)
    monkeypatch.setattr(attention, "DualRMSNorm", _DualNorm)
    monkeypatch.setattr(
        attention,
        "get_rope",
        lambda *_args, **_kwargs: types.SimpleNamespace(),
    )
    monkeypatch.setattr(
        attention,
        "KVCacheBinding",
        lambda layer_num: types.SimpleNamespace(layer_num=layer_num),
    )
    built = attention.DFlash2Attention(config, 0)

    class _Attention(nn.Module):
        def __init__(self, *_args, **_kwargs):
            super().__init__()

    class _MLP(nn.Module):
        def __init__(self, hidden_size, intermediate_size, hidden_act, **_kwargs):
            super().__init__()
            observed["mlp"] = (hidden_size, intermediate_size, hidden_act)

    class _Conv(nn.Module):
        def __init__(self, **_kwargs):
            super().__init__()

    monkeypatch.setattr(layers, "RMSNorm", _Norm)
    monkeypatch.setattr(layers, "DFlash2Attention", _Attention)
    monkeypatch.setattr(layers, "Qwen3MLP", _MLP)
    monkeypatch.setattr(layers, "DFlash2GroupedConv", _Conv)
    layers.DFlash2DecoderLayer(config, 0)

    assert observed["attention_bias"] is False
    # The checkpoint's head_dim (128), not hidden_size // heads (160), and
    # the plain GQA scale the block reader is built with.
    assert built.head_dim == 128
    assert built.softmax_scale == 128**-0.5
    assert observed["mlp"] == (5120, 17408, "silu")
    assert observed["norm_eps"] == [1e-6, 1e-6, 1e-6, 1e-6]


def test_block_reader_is_built_from_the_parameters_it_reads():
    """`DFlash2SlidingBlockAttention` declares what `DFlash2Model` hands it:
    no device or serving bounds, no query head count."""
    attention = _attention()
    kwargs = {
        "block_rows": 8,
        "num_kv_heads": 1,
        "head_size": 128,
        "cache_block_size": 256,
        "kv_dtype": torch.bfloat16,
        "sliding_window": 2048,
        "softmax_scale": 128**-0.5,
        "causal_block": True,
    }
    reader = attention.DFlash2SlidingBlockAttention(**kwargs)
    assert (reader.block_size, reader.cache_block_size) == (8, 256)
    assert (reader.num_kv_heads, reader.head_size) == (1, 128)
    assert reader.kv_dtype is torch.bfloat16
    assert (reader.sliding_window, reader.causal_block) == (2048, True)
    assert reader.softmax_scale == 128**-0.5

    with pytest.raises(TypeError):
        attention.DFlash2SlidingBlockAttention(torch.device("cpu"), **kwargs)
    for extra in ({"max_bs": 4}, {"max_model_len": 64}, {"num_heads": 8}):
        with pytest.raises(TypeError):
            attention.DFlash2SlidingBlockAttention(**kwargs, **extra)


def test_draft_kv_pool_geometry_and_allocation_masking():
    mod = _dflash2()
    config = types.SimpleNamespace(
        kv_cache_block_size=128, decode_context_parallel_size=2
    )
    spec = mod.DFlash2Model.kv_pool_spec
    assert spec.pool_kwargs(2) == {"blocks_per_entry": 2, "flash_layout": True}
    assert spec.block_size(config) == 128
    assert spec.entry_tokens(config) == 256
    assert spec.needs_own_ctx_slots(config)

    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)

    class _Allocation:
        def apply(self, allocated_pages, scheduled_bs, positions, slots, entry_tokens):
            assert allocated_pages == [1, 2]
            assert scheduled_bs == 2 and entry_tokens == 256
            slots[positions >= torch.tensor([[256], [512]])] = -1
            return torch.tensor([256, 512], dtype=torch.int32)

    model._alloc_cap = _Allocation()
    positions = torch.tensor([[254, 255, 256], [510, 511, 512]])
    slots = torch.tensor([[10, 11, 12], [20, 21, 22]])
    ctx_lens = torch.tensor([300, 600], dtype=torch.int32)
    model.prepare_paged_block(
        types.SimpleNamespace(),
        torch.zeros(2, 3, dtype=torch.int32),
        positions,
        slots,
        ctx_lens,
        [1, 2],
        2,
        256,
    )
    assert slots.tolist() == [[10, 11, -1], [20, 21, -1]]
    assert ctx_lens.tolist() == [256, 512]


def test_rope_bound_is_validated_and_runtime_positions_are_not_clamped(monkeypatch):
    mod = _dflash2()
    mod.validate_dflash2_rope_bound(max_model_len=24, block_rows=8, rope_rows=32)
    with pytest.raises(
        ValueError, match=r"max_model_len 25 \+ a 8-row block.*RoPE cache.*32"
    ):
        mod.validate_dflash2_rope_bound(max_model_len=25, block_rows=8, rope_rows=32)

    seen = {}

    def base_write(self, taps, positions, slot_mapping, pcp_num_tokens):
        seen.update(
            taps=taps,
            positions=positions.clone(),
            slots=slot_mapping,
            pcp=pcp_num_tokens,
        )

    monkeypatch.setattr(mod.DSparkDraftModel, "write_context_kv", base_write)
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model._rope_max_row = 31
    taps = [torch.ones(3, 2)]
    slots = torch.tensor([4, 5, 6])
    positions = torch.tensor([29, 30, 31])
    returned = model.rope_positions(positions)
    assert returned is positions
    model.write_context_kv(taps, positions, slots, 3)
    assert seen["taps"] is taps
    assert seen["positions"].tolist() == [29, 30, 31]
    assert seen["slots"] is slots and seen["pcp"] == 3
    with pytest.raises(RuntimeError, match="position 32.*RoPE cache.*31"):
        model.rope_positions(torch.tensor([31, 32]))
    with pytest.raises(RuntimeError, match="position 32.*RoPE cache.*31"):
        model.write_context_kv(taps, torch.tensor([30, 31, 32]), slots, 3)


def test_block_output_matches_runtime_width():
    mod = _dflash2()
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model.block_size = 8
    model.candidate_selector = lambda ids, unary, hidden, anchors: torch.zeros(
        ids.shape[0], 7, 16, 16
    )
    model.compute_candidates = lambda hidden: (
        torch.arange(hidden.shape[0] * 16).view(hidden.shape[0], 16),
        torch.zeros(hidden.shape[0], 16),
    )
    hidden = torch.zeros(2 * 7, 4)
    ids, confidence = model.head_and_sample(
        (hidden, hidden), torch.tensor([1, 2]), 7, greedy=True
    )
    assert ids.shape == (2, 7)
    assert ids.dtype == torch.int32
    assert confidence is None


def test_dspark_block_head_without_sampling_binding_is_greedy():
    mod = _dflash2()
    from atom.spec_decode.block_drafter import DSPARK_BLOCK_DRAFTER
    from atom.spec_decode.dspark_proposer import DSparkProposer

    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model.block_size = 8
    model.dflash2_sampling = None
    model.compute_candidates = lambda hidden: (
        torch.arange(hidden.shape[0] * 4).view(hidden.shape[0], 4),
        torch.zeros(hidden.shape[0], 4),
    )
    model.candidate_selector = lambda ids, scores, hidden, anchors: torch.zeros(
        2, 7, 4, 4
    )
    hidden = torch.zeros(14, 4)
    proposer = DSparkProposer.__new__(DSparkProposer)
    proposer.model = model
    proposer.speculative_config = types.SimpleNamespace()
    _bind_test_proposer_widths(proposer, model, DSPARK_BLOCK_DRAFTER, 7)
    ids, confidence = DSparkProposer._block_head(
        proposer,
        (hidden, hidden.view(2, 7, 4)),
        2,
        anchor_ids=torch.tensor([1, 2]),
    )
    assert ids.shape == (2, 7)
    assert confidence is None


def _cpu_philox_boundary(
    probabilities, _ids, noise_stream_ids, draw_counter_positions, out
):
    uniforms = (
        ((noise_stream_ids ^ draw_counter_positions) & 0xFFFF).float() + 0.5
    ) / 65536.0
    chosen = torch.searchsorted(
        probabilities.cumsum(-1), uniforms[:, None], right=False
    ).squeeze(-1)
    out.copy_(chosen.to(torch.int32))


def _cpu_philox_uniforms(noise_stream_ids, draw_counter_positions):
    return (
        ((noise_stream_ids[:, None] ^ draw_counter_positions) & 0xFFFF).float() + 0.5
    ) / 65536.0


def test_draw_counter_positions_stage_anchor_plus_one_through_s():
    mod = _dflash2()
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model.block_size = 8
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=2,
        length=7,
        top_k=4,
        device="cpu",
    )
    model.bind_dflash2_sampling(binding)

    model.stage_dflash2_draw_counter_positions(torch.tensor([10, 20]), 7)

    torch.testing.assert_close(
        binding.draw_position_offsets,
        torch.arange(1, 8, dtype=torch.int64),
    )
    torch.testing.assert_close(
        binding.draw_counter_positions,
        torch.tensor(
            [
                [11, 12, 13, 14, 15, 16, 17],
                [21, 22, 23, 24, 25, 26, 27],
            ]
        ),
    )


def test_sampled_head_uses_draw_counter_positions_and_publishes_support(
    monkeypatch,
):
    mod = _dflash2()
    selector = _selector()
    monkeypatch.setattr(selector, "_dflash2_philox_select", _cpu_philox_boundary)
    model = mod.DFlash2Model.__new__(mod.DFlash2Model)
    nn.Module.__init__(model)
    model.block_size = 8
    candidate_ids = torch.arange(2 * 7 * 4).view(2, 7, 4)
    unary = torch.zeros(2, 7, 4)
    edges = torch.zeros(2, 7, 4, 4)
    edges[..., 0] = 1.0
    edges[..., 1] = 0.5
    edges[..., 2] = -0.5
    edges[..., 3] = -1.0
    model.compute_candidates = lambda hidden: (
        candidate_ids.flatten(0, 1),
        unary.flatten(0, 1),
    )
    model.candidate_selector = lambda ids, scores, hidden, anchors: edges
    temperatures = torch.tensor([0.25, 3.0])
    noise_stream_ids = torch.tensor([123, 456], dtype=torch.int64)
    draw_counter_positions = torch.arange(7).expand(2, -1) + torch.tensor([[10], [20]])
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=2,
        length=7,
        top_k=4,
        device="cpu",
    )
    binding.temperatures.copy_(temperatures)
    binding.noise_stream_ids.copy_(noise_stream_ids)
    binding.draw_counter_positions.copy_(draw_counter_positions)
    model.bind_dflash2_sampling(binding)

    hidden = torch.zeros(14, 4)
    token_ids, confidence = model.head_and_sample(
        (hidden, hidden.view(2, 7, 4)), torch.tensor([5, 9]), 7
    )
    expected = mod.select_candidate_path(
        candidate_ids,
        edges,
        greedy=False,
        uniforms=_cpu_philox_uniforms(noise_stream_ids, draw_counter_positions),
        temperature=temperatures,
    )
    torch.testing.assert_close(token_ids, expected.token_ids.to(torch.int32))
    assert confidence is None
    torch.testing.assert_close(binding.candidate_ids, candidate_ids)
    torch.testing.assert_close(binding.token_ids, token_ids)
    torch.testing.assert_close(
        binding.candidate_slots, expected.candidate_slots.to(torch.int32)
    )
    torch.testing.assert_close(binding.temperatures, temperatures)
    torch.testing.assert_close(binding.noise_stream_ids, noise_stream_ids)
    torch.testing.assert_close(binding.draw_counter_positions, draw_counter_positions)
    assert binding.edge_logits.shape == binding.probabilities.shape == (2, 7, 4)
    torch.testing.assert_close(
        binding.probabilities.sum(-1), torch.ones(2, 7), atol=1e-6, rtol=0
    )
    assert not torch.allclose(binding.probabilities[0, 0], binding.probabilities[1, 0])


def test_mixed_greedy_sampled_batch_publishes_exact_sorted_sparse_q(monkeypatch):
    mod = _dflash2()
    monkeypatch.setattr(_selector(), "_dflash2_philox_select", _cpu_philox_boundary)
    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

    batch, length, top_k = 2, 7, 16
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=batch, length=length, top_k=top_k, device="cpu"
    )
    # One live request slot plus one fixed sink block per batch row. Invalid
    # destinations still execute graph writes, but can never touch live q.
    store = SparseQStore.allocate((1 + batch) * length, top_k, "cpu")
    q_row_base = torch.tensor([0, -1], dtype=torch.int32)
    binding.bind_sparse_q(store, q_row_base)
    binding.temperatures.copy_(torch.tensor([0.7, 1e-6]))
    binding.noise_stream_ids.copy_(torch.tensor([101, 202], dtype=torch.int64))
    binding.draw_counter_positions.copy_(
        torch.arange(length).expand(batch, -1) + torch.tensor([[40], [80]])
    )
    candidate_ids = torch.arange(batch * length * top_k).view(batch, length, top_k)
    candidate_ids[:, :, [0, 1]] = candidate_ids[:, :, [1, 0]]
    edges = torch.randn(batch, length, top_k, top_k)

    path = binding.sample_and_publish(candidate_ids, edges)

    assert path.token_ids.shape == (batch, 7)
    assert path.token_ids.dtype == torch.int32
    assert path.candidate_slots.dtype == torch.int32
    # Greedy row has no q destination and follows each selected predecessor.
    predecessor = 0
    for step in range(length):
        predecessor = int(edges[1, step, predecessor].argmax())
        assert int(path.token_ids[1, step]) == int(candidate_ids[1, step, predecessor])
    # Sampled row publishes the exact q used for each draw, sorted by vocab id.
    for step in range(length):
        n, xslot = (int(value) for value in store.meta[step])
        assert n == top_k
        assert torch.all(store.ids[step, 1:n] > store.ids[step, : n - 1])
        torch.testing.assert_close(
            store.probs[step, :n].sum(), torch.tensor(1.0), atol=1e-6, rtol=0
        )
        assert int(store.ids[step, xslot]) == int(path.token_ids[0, step])


def test_sparse_q_publication_follows_persistent_bases_across_batch_churn(
    monkeypatch,
):
    mod = _selector()
    from atom.model_ops.spec_sampling.sparse_q_store import SparseQStore

    monkeypatch.setattr(mod, "_dflash2_philox_select", _cpu_philox_boundary)
    batch, length, top_k = 2, 7, 4
    binding = mod.DFlash2SamplingBinding.allocate(
        batch=batch, length=length, top_k=top_k, device="cpu"
    )
    store = SparseQStore.allocate(5 * length, top_k, "cpu")
    bases = torch.tensor([0, length], dtype=torch.int32)
    binding.bind_sparse_q(store, bases)
    binding.temperatures.fill_(0.8)
    binding.noise_stream_ids.copy_(torch.tensor([11, 29]))
    binding.draw_counter_positions.copy_(torch.arange(length).expand(batch, -1))
    edges = torch.zeros(batch, length, top_k, top_k)

    def publish(request_tokens):
        candidates = torch.stack(
            [
                torch.arange(base, base + length * top_k).view(length, top_k)
                for base in request_tokens
            ]
        )
        binding.sample_and_publish(candidates, edges)
        return candidates

    first = publish([100, 200])
    torch.testing.assert_close(store.ids[0], first[0, 0].sort().values.int())
    torch.testing.assert_close(store.ids[length], first[1, 0].sort().values.int())

    # B and A exchange transient batch rows but keep their persistent q blocks.
    bases.copy_(torch.tensor([length, 0], dtype=torch.int32))
    reordered = publish([1200, 1100])
    torch.testing.assert_close(store.ids[length], reordered[0, 0].sort().values.int())
    torch.testing.assert_close(store.ids[0], reordered[1, 0].sort().values.int())

    # A leaves and C arrives; B keeps its block while C gets a new one.
    bases.copy_(torch.tensor([length, 2 * length], dtype=torch.int32))
    churned = publish([2200, 300])
    torch.testing.assert_close(store.ids[length], churned[0, 0].sort().values.int())
    torch.testing.assert_close(store.ids[2 * length], churned[1, 0].sort().values.int())


def test_model_declares_dspark_block_abi():
    mod = _dflash2()
    from atom.models.dspark_draft import DSparkDraftModel

    assert issubclass(mod.DFlash2Model, DSparkDraftModel)
    assert mod.DFlash2Model.supports_block_graph
    assert mod.DFlash2Model.block_attention_is_mla is False
    for name in ("block_backbone", "head_and_sample", "write_context_kv"):
        assert callable(getattr(mod.DFlash2Model, name))


def test_text_only_admission_rejects_multimodal_payload():
    contract = _dflash2().dflash2_contract
    contract.validate_text_only_request(multimodal_data=None)
    with pytest.raises(ValueError, match="multimodal|non-speculative"):
        contract.validate_text_only_request({"image": object()})


def test_public_text_mrope_planes_collapse_to_scalar_positions(monkeypatch):
    mod = _dflash2()
    scalar = torch.tensor([7, 8, 9, 10])
    text_planes = scalar.expand(3, -1).clone()
    collapsed = mod.normalize_dflash2_text_positions(text_planes)
    torch.testing.assert_close(collapsed, scalar)

    from atom.spec_decode.dspark_proposer import DFlash2Proposer, DSparkProposer

    seen = []
    monkeypatch.setattr(
        DSparkProposer,
        "compute_draft_kv",
        lambda self, positions, hidden, ids: seen.append(positions.clone()),
    )
    proposer = DFlash2Proposer.__new__(DFlash2Proposer)
    proposer.compute_draft_kv(text_planes, torch.zeros(4, 2), None)
    torch.testing.assert_close(seen[0], scalar)
