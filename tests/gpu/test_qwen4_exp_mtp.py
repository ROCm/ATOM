# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Qwen MTP history recovery must equal execution of accepted tokens only."""

import sys
from types import SimpleNamespace

import pytest
import torch

from atom.model_ops.attentions import qwen4_exp_attn
from atom.model_ops.qwen4_exp.ops.ple import advance_ngram_state, dilated_causal_conv1d
from atom.model_ops.qwen4_exp.ops.qsa import (
    qsa_apply_mrope,
    qsa_compressed_slots,
    qsa_draft_decode_metadata,
    qsa_expand_block_indices,
    qsa_paged_mqa_logits,
    qsa_select_paged_groups,
    qsa_select_paged_tokens,
    qsa_sparse_paged_gqa,
)
from atom.spec_decode.draft_graph import StagedInput


def test_qwen_mtp_does_not_import_deepseek_when_pcp_disabled(monkeypatch):
    from atom.spec_decode import eagle_proposer

    monkeypatch.setattr(eagle_proposer, "get_pcp_world_size", lambda: 1)
    monkeypatch.setitem(sys.modules, "atom.models.deepseek_v2", None)
    assert not eagle_proposer._pcp_active_for_draft_model(SimpleNamespace())


def test_rtpllm_mtp_hooks_are_instance_scoped_without_rtp_import():
    from atom.model_ops.attention_gdn import GatedDeltaNet
    from atom.models.qwen4_exp import Qwen4ExpDecoderLayer
    from atom.plugin.rtpllm.models.qwen4_exp_mtp_hooks import (
        _rtp_apply_ple,
        _rtp_spec_conv1d_update,
        bind_qwen4_exp_mtp_hooks,
    )

    ple_layer = Qwen4ExpDecoderLayer.__new__(Qwen4ExpDecoderLayer)
    torch.nn.Module.__init__(ple_layer)
    ple_layer.ple = torch.nn.Identity()
    ple_layer.layer_type = "full_attention"
    # As `__init__` binds it under a plugin host, where nothing records.
    ple_layer.may_take_region = False

    gdn_layer = Qwen4ExpDecoderLayer.__new__(Qwen4ExpDecoderLayer)
    torch.nn.Module.__init__(gdn_layer)
    gdn_layer.ple = None
    gdn_layer.layer_type = "linear_attention"
    gdn_layer.may_take_region = False
    gdn_layer.linear_attn = torch.nn.Module()
    gdn_layer.linear_attn.attn = torch.nn.Module()
    gdn = GatedDeltaNet.__new__(GatedDeltaNet)
    torch.nn.Module.__init__(gdn)
    gdn_layer.linear_attn.attn.impl = gdn

    bind_qwen4_exp_mtp_hooks(torch.nn.ModuleList([ple_layer, gdn_layer]))

    assert ple_layer._apply_ple.__func__ is _rtp_apply_ple
    assert gdn._spec_conv1d_update.__func__ is _rtp_spec_conv1d_update
    assert Qwen4ExpDecoderLayer._apply_ple is not _rtp_apply_ple
    assert GatedDeltaNet._spec_conv1d_update is not _rtp_spec_conv1d_update


def test_rtpllm_spec_conv_hook_forwards_gating_only_without_block_map(monkeypatch):
    from atom.model_ops.attention_gdn import GatedDeltaNet
    from atom.plugin.rtpllm.models.qwen4_exp_mtp_hooks import (
        _rtp_spec_conv1d_update,
    )

    seen = {}

    def native(self, *args, gating=None):
        seen.update(args=args, gating=gating)
        return "native"

    monkeypatch.setattr(GatedDeltaNet, "_spec_conv1d_update", native)
    gdn = GatedDeltaNet.__new__(GatedDeltaNet)
    gating = object()
    args = ("qkv", "state", "weights", SimpleNamespace(), None, True)
    # No block map: the native conv update, gates and all.
    assert _rtp_spec_conv1d_update(gdn, *args, gating=gating) == "native"
    assert seen == {"args": args, "gating": gating}
    # A block map: RTP-LLM's conv update, which computes no gates.
    mapped = SimpleNamespace(rtp_target_verify_block_map=torch.zeros(1))
    with pytest.raises(ValueError, match="gating"):
        _rtp_spec_conv1d_update(gdn, *args[:3], mapped, None, False, gating=gating)


@pytest.fixture
def qsa_rope():
    from atom.model_ops.qwen4_exp.qsa_attention import build_qwen4_exp_rope

    config = SimpleNamespace(
        head_dim=256,
        max_position_embeddings=8192,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
            "mrope_section": [11, 11, 10],
            "mrope_interleaved": True,
        },
    )
    return build_qwen4_exp_rope(config, 128).to("cuda")


@pytest.mark.parametrize("tokens", [1, 2, 4])
@pytest.mark.parametrize("padding", [0, 5])
@pytest.mark.parametrize("mrope", [False, True])
def test_middle_prefill_draft_preserves_position_axes(
    monkeypatch, qsa_rope, tokens, padding, mrope
):
    from atom.spec_decode import eagle_proposer

    device = "cuda"
    positions = torch.arange(tokens + padding, device=device) + 16
    if mrope:
        positions = (
            positions[None, :] + torch.tensor([0, 20, 40], device=device)[:, None]
        )
    original_positions = positions.clone()
    # A token-graph replay hands the whole padded bucket's hidden rows.
    hidden = torch.randn(tokens + padding, 4, 128, device=device, dtype=torch.bfloat16)
    expected_positions = positions[..., :tokens] + 1
    expected_q, _ = qsa_apply_mrope(qsa_rope, expected_positions, hidden[:tokens])
    anchor = torch.tensor([99], device=device)
    context = SimpleNamespace(
        scheduled_bs=1,
        scheduled_tokens=tokens,
        is_draft=False,
        draft_anchor_overrides=anchor,
    )
    monkeypatch.setattr(
        eagle_proposer, "get_forward_context", lambda: SimpleNamespace(context=context)
    )
    monkeypatch.setattr(eagle_proposer, "_pcp_active_for_draft_model", lambda _: False)
    seen = []

    def draft_model(input_ids, positions, hidden_states):
        assert context.is_draft
        torch.testing.assert_close(positions, expected_positions)
        torch.testing.assert_close(input_ids[-1:], anchor)
        actual_q, _ = qsa_apply_mrope(qsa_rope, positions, hidden_states)
        torch.testing.assert_close(actual_q, expected_q, rtol=0, atol=0)
        seen.append(True)

    drafter = SimpleNamespace(
        model=draft_model,
        prepare_inputs=lambda _: torch.tensor([tokens - 1], device=device),
        aux_for=lambda _: None,
        _draft_returns_head_input=False,
        runner=SimpleNamespace(
            tokenID_processor=SimpleNamespace(
                input_ids=SimpleNamespace(gpu=torch.arange(tokens + 1, device=device))
            )
        ),
    )
    eagle_proposer.EagleProposer.compute_draft_kv(drafter, positions, hidden, [99])
    assert seen == [True]
    assert not context.is_draft
    torch.testing.assert_close(positions, original_positions)


@pytest.mark.parametrize("is_draft", [False, True])
@pytest.mark.parametrize("k", [1, 2, 3])
@torch.inference_mode()
def test_qsa_rope_cache_matches_implicit_positions(monkeypatch, qsa_rope, is_draft, k):
    from atom.model_ops.layernorm import GemmaRMSNorm
    from atom.model_ops.qwen4_exp import qsa_attention

    torch.manual_seed(2026)
    device, block, ratio, pages = "cuda", 16, 4, 258
    indexer = qsa_attention.Qwen4ExpIndexer.__new__(qsa_attention.Qwen4ExpIndexer)
    torch.nn.Module.__init__(indexer)
    indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim = 4, 1, 128
    indexer.token_topk, indexer.compress_ratio = 2048, ratio
    indexer.rotary_emb = qsa_rope
    indexer.is_norm_rope_fused = qsa_attention.qsa_norm_rope_supported(qsa_rope)
    indexer.q_layernorm = GemmaRMSNorm(128).to(device=device, dtype=torch.bfloat16)
    indexer.k_layernorm = GemmaRMSNorm(128).to(device=device, dtype=torch.bfloat16)
    # Supply packed projection output; exercise the real norm/RoPE/cache/selection.
    indexer.index_qk_proj = lambda hidden, otype: hidden
    monkeypatch.setattr(
        qsa_attention,
        "get_forward_context",
        lambda: SimpleNamespace(
            context=SimpleNamespace(is_draft=is_draft, is_prefill=count > 1)
        ),
    )
    layers = [
        SimpleNamespace(
            indexer=indexer,
            raw_key_cache=torch.zeros(
                pages, block, 1, 128, device=device, dtype=torch.bfloat16
            ),
            compressed_key_cache=torch.zeros(
                pages, block // ratio, 1, 128, device=device, dtype=torch.bfloat16
            ),
            cache_page_size=block,
            is_raw_key_windowed=False,
            compressed_key_scale=None,
            _flydsl_scorer=None,
            # What `bind_caches` sets over this BF16 compressed cache.
            is_compressed_key_store_fused=indexer.is_norm_rope_fused,
            rope_position_cache=(
                torch.zeros(pages, block, 1, 3, device=device, dtype=torch.int64)
                if cached
                else None
            ),
        )
        for cached in (False, True)
    ]
    tables = torch.randperm(pages, device=device).to(torch.int32)[None]
    start = 0
    # Short middle chunks cross a group/page; later rows exceed the 512-group
    # budget, then exercise a verification-width pass and single-token drafts.
    for count in (15, 2, 1, 4075, k + 1, 1, 1):
        logical = torch.arange(start, start + count, device=device)
        slots = tables[0, logical // block].long() * block + logical % block
        positions = (logical + int(is_draft))[None].expand(3, -1)
        logical = torch.cat((logical, logical.new_full((2,), -1)))
        slots = torch.cat((slots, slots.new_full((2,), -1)))
        positions = torch.cat((positions, positions.new_zeros((3, 2))), dim=1)
        requests = torch.zeros(count + 2, device=device, dtype=torch.int32)
        requests[-2:] = -1
        compressed = torch.empty_like(slots)
        qsa_compressed_slots(slots, logical, ratio, compressed)
        metadata = SimpleNamespace(
            block_tables=tables,
            token_to_req=requests,
            logical_positions=logical,
            slot_mapping=slots,
            compressed_slot_mapping=compressed,
            seq_lens=torch.tensor([start + count], device=device, dtype=torch.int32),
            max_seq_len=start + count,
        )
        originals = [x.clone() for x in (logical, slots, compressed)]
        hidden = torch.randn(count + 2, 640, device=device, dtype=torch.bfloat16)
        selected = [
            qsa_attention.Qwen4ExpAttention._select_tokens(
                layer, hidden, positions, metadata
            )
            for layer in layers
        ]
        torch.testing.assert_close(selected[0], selected[1], rtol=0, atol=0)
        assert (selected[0][-2:] == -1).all()
        for name in ("raw_key_cache", "compressed_key_cache"):
            torch.testing.assert_close(
                getattr(layers[0], name), getattr(layers[1], name), rtol=0, atol=0
            )
        for actual, expected in zip((logical, slots, compressed), originals):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        start += count

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = [
            qsa_attention.Qwen4ExpAttention._select_tokens(
                layer, hidden, positions, metadata
            )
            for layer in layers
        ]
    for _ in range(3):
        hidden.normal_()
        graph.replay()
        for layer, actual in zip(layers, captured):
            expected = qsa_attention.Qwen4ExpAttention._select_tokens(
                layer, hidden, positions, metadata
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(captured[0], captured[1], rtol=0, atol=0)


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_decode_mrope_storage_matches_padded_graph_stride(monkeypatch, k):
    import numpy as np

    from atom.model_ops.attentions.gdn_attn import GDNAttentionMetadataBuilder
    from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpMetadataBuilder

    class Group:
        """The decode group, as far as the MRoPE planes are concerned."""

        def __init__(self):
            self.counts = []

        def set_count(self, buffer, count):
            self.counts.append((buffer, count))

        def publish(self):
            for buffer, count in self.counts:
                buffer.gpu.view(-1)[:count] = buffer.cpu.view(-1)[:count]
            self.counts = []

    builder = object.__new__(Qwen4ExpMetadataBuilder)
    cpu = torch.full((3, 32), -999, dtype=torch.int64)
    gpu = torch.full_like(cpu, -777)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(max_model_len=8192),
        use_mrope=True,
        forward_vars={
            "mrope_positions": SimpleNamespace(cpu=cpu, np=cpu.numpy(), gpu=gpu),
            "cu_seqlens_q": SimpleNamespace(np=np.zeros(33, dtype=np.int32)),
        },
        h2d_groups={
            "decode_metadata": Group(),
            "mrope": SimpleNamespace(check_writable=lambda: None),
        },
        _mrope_positions_view=lambda n: gpu.as_strided((3, n), (n, 1)),
    )
    for name in ("_stage_qsa", "_stage_ple", "_finish_qsa", "_finish_ple"):
        setattr(builder, name, lambda *args, **kwargs: None)
    width = k + 1

    def stage(self, batch, running_bs, running_tokens, max_seqlen_q, group):
        return (
            SimpleNamespace(max_seqlen_q=max_seqlen_q),
            self._build_mrope_decode_positions(
                batch,
                batch.context_lens,
                group,
                running_tokens=running_tokens,
            ),
        )

    monkeypatch.setattr(GDNAttentionMetadataBuilder, "stage_decode", stage)
    monkeypatch.setattr(
        GDNAttentionMetadataBuilder, "finish_decode", lambda *args: None
    )
    # Shrinking requests must not expose the previous batch's axis/tail data.
    for scheduled in (4, 3, 1):
        tokens = scheduled * width
        ends = np.arange(scheduled) * 100 + width
        expected = np.tile(
            np.concatenate([np.arange(end - width, end) for end in ends]), (3, 1)
        )
        batch = SimpleNamespace(
            is_dummy_run=False,
            total_tokens_num_decode=tokens,
            total_seqs_num_decode=scheduled,
            num_scheduled_tokens=np.full(scheduled, width, dtype=np.int32),
            context_lens=ends,
            req_ids=tuple(range(scheduled)),
            mrope_position_deltas={},
        )
        _, positions = builder.prepare_decode(batch, 4, 4 * width, width)
        reference = torch.from_numpy(expected)
        # The running tokens, the scheduled ones first and zeros after.
        assert positions.shape == (3, 4 * width) and positions.stride(0) == 4 * width
        torch.testing.assert_close(positions[:, :tokens], reference)
        graph_positions = builder.model_runner._mrope_positions_view(4 * width)
        torch.testing.assert_close(graph_positions[:, :tokens], reference)
        assert not graph_positions[:, tokens:].count_nonzero()


@pytest.mark.parametrize("opted_in", [True, False])
def test_mrope_draft_graph_declares_positions_with_the_batch_at_axis_1(opted_in):
    """Qwen3.8's MTP head declares its steps 1+ with `[3, bs]` positions; an
    MRoPE draft model that has not opted in still declares no pass."""
    from atom.models.qwen4_exp_mtp import Qwen4ExpMTP
    from atom.spec_decode.eagle_proposer import EagleProposer

    proposer = SimpleNamespace(
        runner=SimpleNamespace(use_mrope=True),
        mtp_k=3,
        speculative_config=SimpleNamespace(
            draft_model_hf_config=SimpleNamespace(hidden_size=8, hc_count=2)
        ),
        model=object.__new__(Qwen4ExpMTP) if opted_in else SimpleNamespace(),
        dtype=torch.bfloat16,
        _step_forward=lambda *a, **kw: None,
        _step_head=lambda *a, **kw: None,
        _step_warmup_inputs=lambda *a, **kw: None,
        lossless=None,
    )
    graphs = EagleProposer._declare_draft_graphs(proposer)
    if not opted_in:
        assert graphs == () and proposer.step is None
        return
    (graph,) = graphs
    assert graph.inputs["positions"] == StagedInput(
        shape=(3,), dtype=torch.int64, batch_dim=1
    )
    assert graph.inputs["hidden_states"].shape == (2, 8)
    assert proposer._reuse_step_buffers


def test_draft_qsa_view_drops_only_graph_padding():
    from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpQSAMetadata

    token_buffer = torch.arange(16)
    metadata = Qwen4ExpQSAMetadata(
        torch.zeros(4, 2, dtype=torch.int32),
        token_buffer,
        token_buffer.clone(),
        token_buffer.to(torch.int32),
        token_buffer.clone(),
        torch.full((4,), 100, dtype=torch.int32),
        128,
    )
    draft = metadata.for_tokens(12)
    assert metadata.slot_mapping.numel() == 16
    for name in (
        "slot_mapping",
        "compressed_slot_mapping",
        "token_to_req",
        "logical_positions",
    ):
        assert getattr(draft, name).numel() == 12
        assert getattr(draft, name).data_ptr() == getattr(metadata, name).data_ptr()
    assert draft.block_tables is metadata.block_tables
    assert draft.seq_lens is metadata.seq_lens


def test_qsa_prefill_pages_only_the_scheduled_requests(monkeypatch):
    """A prefill of fewer requests than its `running_bs` uploads a block table
    of `running_bs` rows for the drafter; QSA pages through the scheduled
    requests' rows alone, one a sequence length (#3160)."""
    monkeypatch.setattr(qwen4_exp_attn, "qsa_compressed_slots", lambda *args: None)
    running_bs, num_reqs, num_tokens = 16, 14, 40
    builder = object.__new__(qwen4_exp_attn.Qwen4ExpMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(hf_config=SimpleNamespace(indexer_compress_ratio=4)),
        forward_vars={
            "qsa_token_to_req": SimpleNamespace(gpu=torch.zeros(64, dtype=torch.int32)),
            "qsa_logical_positions": SimpleNamespace(
                gpu=torch.zeros(64, dtype=torch.int64)
            ),
            "qsa_compressed_slots": torch.zeros(64, dtype=torch.int64),
        },
    )
    attn_metadata = SimpleNamespace(
        block_tables=torch.zeros(running_bs, 8, dtype=torch.int32),
        slot_mapping=torch.zeros(64, dtype=torch.int64),
        context_lens=torch.ones(running_bs, dtype=torch.int32),
        max_seqlen_k=8,
    )

    qsa = builder._finish_qsa(attn_metadata, num_reqs, num_tokens)

    assert qsa.block_tables.shape[0] == qsa.seq_lens.numel() == num_reqs
    assert qsa.block_tables.data_ptr() == attn_metadata.block_tables.data_ptr()


def test_draft_allocation_profile_does_not_require_qsa_pools():
    from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpMetadataBuilder

    slots = torch.zeros(16, dtype=torch.int64)
    builder = object.__new__(Qwen4ExpMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        forward_vars={
            "slot_mapping": SimpleNamespace(gpu=slots),
            "context_lens": SimpleNamespace(gpu=torch.zeros(16, dtype=torch.int32)),
        }
    )
    for positions in (torch.zeros(4), torch.zeros(3, 4)):
        metadata = builder.prepare_mtp_decode(4, 1, 16, positions)
        assert metadata["qsa_metadata"] is None
        assert metadata["slot_mapping"].numel() == 4
        assert metadata["slot_mapping"].data_ptr() == slots.data_ptr()


def test_qwen_replay_uses_shared_record_dtype_and_preserves_state_dtype(monkeypatch):
    from atom.model_ops.attentions.gdn_attn import STATE_SLOT_CLASS
    from atom.model_ops.attentions.qwen4_exp_attn import Qwen4ExpMetadataBuilder

    config = SimpleNamespace(
        torch_dtype=torch.bfloat16,
        hf_config=SimpleNamespace(mamba_ssm_dtype="float32", ple_layer_ids=[]),
    )
    qwen = object.__new__(Qwen4ExpMetadataBuilder)
    qwen.model_runner = SimpleNamespace(config=config)
    qwen._state_shape_for_runner = lambda: ((3, 32), (2, 4, 4))
    qwen._replayssm_buffer_shapes = lambda: ((2, 16, 4), (2, 16, 4), (2, 16))
    qwen.num_state_layers = lambda: 2
    # The verify route is pinned in tests/model_ops/test_replayssm_launch_config.py.
    qwen._resolve_replayssm_route = lambda *args: None

    # Exercise the real allocator and byte accounting without requiring a GPU.
    zeros = torch.zeros

    def cpu_zeros(*args, **kwargs):
        assert kwargs.pop("device") == "cuda"
        return zeros(*args, device="cpu", **kwargs)

    monkeypatch.setattr(torch, "zeros", cpu_zeros)
    slots = 3
    caches = qwen.allocate_per_req_cache({STATE_SLOT_CLASS: slots})
    assert caches["mamba_k_cache"].dtype == torch.bfloat16
    assert caches["mamba_v_cache"].dtype == torch.float32
    assert caches["replayssm_buf_k"].dtype == torch.bfloat16
    assert caches["replayssm_buf_u"].dtype == torch.bfloat16
    assert caches["replayssm_buf_g"].dtype == torch.float32
    allocated = sum(
        caches[name].numel() * caches[name].element_size()
        for name in (
            "replayssm_buf_k",
            "replayssm_buf_u",
            "replayssm_buf_g",
            "replayssm_flush_arrivals",
        )
    )
    assert qwen._replayssm_bytes_per_slot() * slots == allocated


def conv_reference(x, past, weight, dilation):
    combined = torch.cat((past.T, x))
    history = past.shape[1]
    result = torch.zeros_like(x, dtype=torch.float32)
    for tap in range(weight.shape[1]):
        start = history - (weight.shape[1] - 1 - tap) * dilation
        result += combined[start : start + len(x)].float() * weight[:, tap].float()
    result = result.to(x.dtype).float()
    return (result * torch.sigmoid(result)).to(x.dtype)


def test_mtp_shared_projection_uses_full_width_hidden_norm():
    from atom.model_ops.qwen4_exp.hyperconnection import Qwen4ExpGroupedRMSNorm
    from atom.models.qwen4_exp_mtp import Qwen4ExpMultiTokenPredictor

    class IdentityDecoder(torch.nn.Module):
        def forward(self, positions, hidden, input_ids, selected_rows=None):
            return hidden

    torch.manual_seed(17)
    n, hc, width, eps = 5, 4, 64, 1e-6
    model = Qwen4ExpMultiTokenPredictor.__new__(Qwen4ExpMultiTokenPredictor)
    torch.nn.Module.__init__(model)
    model.hc_count, model.hidden_size = hc, width
    model.pre_fc_norm_hidden = Qwen4ExpGroupedRMSNorm(hc * width, hc * width, eps)
    model.pre_fc_norm_embedding = Qwen4ExpGroupedRMSNorm(width, width, eps)
    model.fc_hidden = torch.nn.Linear(width, width, bias=False)
    model.fc_embedding = torch.nn.Linear(width, width, bias=False)
    model.layers = torch.nn.ModuleList([IdentityDecoder()])
    model = model.to(device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(n, hc, width, device="cuda", dtype=torch.bfloat16)
    hidden *= torch.tensor([0.1, 1, 2, 5], device="cuda")[None, :, None]
    embedding = torch.randn(n, width, device="cuda", dtype=torch.bfloat16)

    def norm(x):
        x32 = x.float()
        return (x32 * torch.rsqrt(x32.square().mean(-1, keepdim=True) + eps)).to(
            x.dtype
        )

    with torch.inference_mode():
        expected = model.fc_hidden(norm(hidden.flatten(1)).view(n, hc, width))
        expected += model.fc_embedding(norm(embedding))[:, None, :]
        actual = model(None, torch.arange(n, device="cuda"), hidden, embedding)
    assert actual.shape == (n, hc, width)
    torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.01)


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("dilation", [1, 3, 4])
@pytest.mark.parametrize("width", [2, 3])
def test_ple_recovers_every_accepted_prefix(k, dilation, width):
    torch.manual_seed(42)
    device, channels, taps, eos = "cuda", 37, 4, 99
    history = (taps - 1) * dilation
    weight = torch.randn(channels, taps, device=device, dtype=torch.bfloat16) * 0.1
    conv_state = torch.randn(
        7, channels, history + k, device=device, dtype=torch.bfloat16
    )
    token_state = torch.full((7, width + k), -77, device=device, dtype=torch.int64)
    slots = torch.tensor([[4, 6], [1, 5], [-1, 3]], device=device, dtype=torch.int32)[
        :, 0
    ]
    has = torch.tensor([False, False, False], device=device)
    untouched_conv, untouched_tokens = conv_state[0].clone(), token_state[0].clone()
    past = [
        torch.zeros(channels, history, device=device, dtype=torch.bfloat16)
        for _ in range(2)
    ]
    past_ids = [
        torch.full((width,), eos, device=device, dtype=torch.int64) for _ in range(2)
    ]
    accepted = torch.ones(3, device=device, dtype=torch.int32)
    # Start with ordinary prefill; follow with repeated partial/full rejection.
    for iteration in range(k + 4):
        lengths = [11, 4, 0] if iteration == 0 else [k + 1, k + 1, k + 1]
        starts = torch.tensor(
            [0, lengths[0], sum(lengths[:2]), sum(lengths)],
            device=device,
            dtype=torch.int32,
        )
        x = torch.randn(sum(lengths), channels, device=device, dtype=torch.bfloat16)
        ids = torch.randint(0, 120, (sum(lengths),), device=device, dtype=torch.int64)
        spec = accepted if iteration else None
        context = advance_ngram_state(
            ids,
            starts,
            token_state,
            slots,
            slots,
            has,
            eos,
            history_width=width,
            num_accepted_tokens=spec,
        )
        actual = dilated_causal_conv1d(
            x,
            weight,
            conv_state,
            starts,
            slots,
            slots,
            has,
            dilation,
            spec,
        )
        for req in range(2):
            start, end = int(starts[req]), int(starts[req + 1])
            expected = conv_reference(x[start:end], past[req], weight, dilation)
            torch.testing.assert_close(
                actual[start:end], expected, rtol=0.01, atol=0.001
            )
            torch.testing.assert_close(context[req], past_ids[req])
            count = lengths[req] if not iteration else 1 + (iteration + req) % (k + 1)
            past[req] = torch.cat((past[req], x[start : start + count].T), dim=1)[
                :, -history:
            ]
            past_ids[req] = torch.cat((past_ids[req], ids[start : start + count]))[
                -width:
            ]
            accepted[req] = count if iteration else 1
        if iteration:
            assert torch.count_nonzero(actual[sum(lengths[:2]) :]) == 0
        has[:2] = True
        torch.testing.assert_close(conv_state[0], untouched_conv)
        torch.testing.assert_close(token_state[0], untouched_tokens)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_qsa_draft_slots_follow_accepted_tail_and_page_boundary(k):
    device, block, ratio = "cuda", 16, 4
    tables = torch.tensor(
        [[7, 3, 9], [2, 8, 6], [1, 4, 5]], device=device, dtype=torch.int32
    )
    lengths = torch.tensor([17 + k, 32 + k, 42], device=device, dtype=torch.int32)
    rejects = torch.tensor([k, k - 1], device=device, dtype=torch.int32)
    slots = torch.empty(3, device=device, dtype=torch.int64)
    logical, compressed = torch.empty_like(slots), torch.empty_like(slots)
    reqs = torch.empty(3, device=device, dtype=torch.int32)
    qsa_draft_decode_metadata(
        lengths, tables, rejects, slots, logical, reqs, compressed, 2, block, ratio
    )
    assert lengths.tolist() == [17, 33, 0]
    assert logical.tolist() == [16, 32, -1]
    assert slots.tolist() == [3 * block, 6 * block, -1]
    assert reqs.tolist() == [0, 1, -1]
    assert compressed.tolist() == [-1, -1, -1]
    lengths[:2] += 3
    qsa_draft_decode_metadata(
        lengths, tables, None, slots, logical, reqs, compressed, 2, block, ratio
    )
    assert compressed.tolist() == [
        (3 * block + 3) // ratio,
        (6 * block + 3) // ratio,
        -1,
    ]
    lengths.zero_()
    qsa_draft_decode_metadata(
        lengths, tables, None, slots, logical, reqs, compressed, 2, block, ratio
    )
    assert slots.tolist() == [-1, -1, -1]
    assert compressed.tolist() == [-1, -1, -1]


@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("start", [15, 2047, 2063])
def test_qsa_verification_is_causal_and_matches_individual_queries(k, start):
    """Future draft keys must not enter an earlier query's selected context."""
    torch.manual_seed(93)
    device, block, ratio, budget = "cuda", 16, 4, 2048
    rows, pages = k + 1, 132
    positions = torch.arange(start, start + rows, device=device)
    # A permuted physical layout exercises page translation, not only masking.
    tables = torch.randperm(pages, device=device).to(torch.int32)[None]
    requests = torch.zeros(rows, dtype=torch.int32, device=device)
    lengths = torch.tensor([start + rows], dtype=torch.int32, device=device)
    index_q = torch.randn(rows, 4, 128, dtype=torch.bfloat16, device=device)
    compressed = torch.randn(
        pages, block // ratio, 1, 128, dtype=torch.bfloat16, device=device
    )
    selected = qsa_select_paged_tokens(
        index_q, compressed, tables, requests, positions, lengths, budget, ratio
    )
    query = torch.randn(rows, 24, 256, dtype=torch.bfloat16, device=device)
    keys = torch.randn(pages, block, 2, 256, dtype=torch.bfloat16, device=device)
    values = torch.randn_like(keys)
    batched = qsa_sparse_paged_gqa(
        query, keys, values, selected, tables, requests, num_decode_requests=1
    )
    for row in range(rows):
        visible = selected[row][selected[row] >= 0]
        assert (
            visible.numel()
            == min((start + row + 1) // ratio * ratio, budget)
            + (start + row + 1) % ratio
        )
        assert visible.unique().numel() == visible.numel()
        assert int(visible.max()) <= start + row
        individual = qsa_select_paged_tokens(
            index_q[row : row + 1],
            compressed,
            tables,
            requests[row : row + 1],
            positions[row : row + 1],
            lengths.new_tensor([start + row + 1]),
            budget,
            ratio,
        )
        torch.testing.assert_close(individual, selected[row : row + 1])
        reference = qsa_sparse_paged_gqa(
            query[row : row + 1],
            keys,
            values,
            individual,
            tables,
            requests[row : row + 1],
            num_decode_requests=1,
        )
        torch.testing.assert_close(
            batched[row : row + 1], reference, rtol=0.001, atol=0.001
        )


def _qsa_index_batch(prefixes, query_lens, seed, block=64, ratio=4):
    """Index queries and a paged compressed-key cache for prefill chunks with
    the given prefixes, on non-consecutive pages."""
    device = "cuda"
    gen = torch.Generator(device=device).manual_seed(seed)
    seq_lens = [p + q for p, q in zip(prefixes, query_lens)]
    pages_per_req = [-(-s // block) for s in seq_lens]
    width = max(pages_per_req)
    pool = torch.randperm(sum(pages_per_req) + width, device=device, generator=gen)
    tables = pool[: len(seq_lens) * width].view(len(seq_lens), width).to(torch.int32)
    positions = torch.cat(
        [torch.arange(p, p + q, device=device) for p, q in zip(prefixes, query_lens)]
    )
    requests = torch.cat(
        [
            torch.full((q,), r, dtype=torch.int32, device=device)
            for r, q in enumerate(query_lens)
        ]
    )
    lengths = torch.tensor(seq_lens, dtype=torch.int32, device=device)
    index_q = torch.randn(
        positions.numel(), 4, 128, dtype=torch.bfloat16, device=device, generator=gen
    )
    compressed = torch.randn(
        pool.numel(),
        block // ratio,
        1,
        128,
        dtype=torch.bfloat16,
        device=device,
        generator=gen,
    )
    return index_q, compressed, tables, requests, positions, lengths, max(seq_lens)


# The FlyDSL index scorer is built for gfx942.
_SCORERS = [False, pytest.param(True, marks=pytest.mark.arch("gfx942"))]


_QSA_BATCHES = {
    # A prefixed chunk and a fresh request; 2503 rows do not split evenly.
    "2503-rows": ((5000, 0), (1500, 1003)),
    # The smallest sharded forward (> HC_QUANT_ROWS_MAX): TP4 gives 257-row
    # shards, TP8 129-row shards.
    "1025-rows": ((6000,), (1025,)),
}


@pytest.mark.parametrize("calls", ["shard", "half-shard", "200-rows"])
@pytest.mark.parametrize("allow_flydsl", _SCORERS, ids=["triton", "flydsl"])
@pytest.mark.parametrize("tp", [2, 4, 8])
@pytest.mark.parametrize("batch", list(_QSA_BATCHES))
def test_qsa_row_sharded_selection_matches_whole_batch(batch, tp, allow_flydsl, calls):
    """Sequence-parallel prefill selects each rank's rows and gathers the
    groups before expanding. The whole batch is scored in one call, which
    takes the >256-row scorer (FlyDSL in serving prefill, else Triton MFMA).
    The shards take that scorer too when they exceed 256 rows: in one call
    ("shard") or chunked in two ("half-shard": TP2 / TP4 at 2503 rows and
    TP2 at 1025 rows stay above 256 per call). Smaller calls ("200-rows",
    129-row TP8 shards, other half shards) take the stacked <=256-row scorer. The scorers' logits differ in the last FP32 bits only (see
    `test_qsa_index_scorers_agree_on_visible_logits`), so the selection is
    expected to match unless a top-k boundary is tied that closely."""
    ratio, budget = 4, 2048
    index_q, compressed, tables, requests, positions, lengths, max_seq = (
        _qsa_index_batch(*_QSA_BATCHES[batch], seed=7)
    )
    rows = positions.numel()
    common = {
        "token_topk": budget,
        "compress_ratio": ratio,
        "max_seq_len": max_seq,
        "allow_flydsl": allow_flydsl,
    }
    whole = qsa_select_paged_tokens(
        index_q, compressed, tables, requests, positions, lengths, **common
    )

    # The scored width, as `qsa_select_paged_groups` bounds it.
    columns = min(
        tables.shape[1] * compressed.shape[1],
        1 << ((max_seq + ratio - 1) // ratio - 1).bit_length(),
    )
    chunk = -(-rows // tp)
    rows_per_call = {"shard": None, "half-shard": -(-chunk // 2), "200-rows": 200}
    per_call = rows_per_call[calls]
    workspace = (
        {} if per_call is None else {"logits_workspace_bytes": per_call * columns * 4}
    )
    shards = []
    for rank in range(tp):
        local = slice(rank * chunk, min((rank + 1) * chunk, rows))
        groups, output_width = qsa_select_paged_groups(
            index_q[local],
            compressed,
            tables,
            requests[local],
            positions[local],
            lengths,
            **workspace,
            **common,
        )
        shards.append(
            torch.nn.functional.pad(groups, (0, 0, 0, chunk - groups.shape[0]))
        )
    gathered = torch.cat(shards)[:rows]
    sharded = qsa_expand_block_indices(
        gathered,
        positions,
        lengths,
        requests,
        ratio,
        budget,
        output_width=output_width,
    )
    assert sharded.shape == whole.shape
    assert torch.equal(sharded, whole)


@pytest.mark.parametrize("allow_flydsl", _SCORERS, ids=["triton", "flydsl"])
def test_qsa_index_scorers_agree_on_visible_logits(allow_flydsl):
    """Which scorer a row gets depends on the row count of its call (stacked
    up to 256 rows, FlyDSL / Triton MFMA above), so row sharding can move a
    row across that boundary. The scorers must agree on every visible logit
    up to FP32 rounding; only a top-k tie that close can then select
    differently."""
    ratio = 4
    index_q, compressed, tables, requests, positions, lengths, max_seq = (
        _qsa_index_batch(*_QSA_BATCHES["2503-rows"], seed=11)
    )
    rows = positions.numel()
    columns = min(
        tables.shape[1] * compressed.shape[1],
        1 << ((max_seq + ratio - 1) // ratio - 1).bit_length(),
    )

    def score(rows_per_call):
        logits, visible = [], []
        for start in range(0, rows, rows_per_call):
            part = slice(start, min(start + rows_per_call, rows))
            starts = torch.empty(
                part.stop - start, dtype=torch.int32, device=index_q.device
            )
            out, ends = qsa_paged_mqa_logits(
                index_q[part],
                compressed,
                tables,
                requests[part],
                positions[part],
                lengths,
                ratio,
                max_columns=columns,
                row_starts=starts,
                allow_flydsl=allow_flydsl,
            )
            col = torch.arange(out.shape[1], device=out.device)[None]
            logits.append(out)
            visible.append((col >= starts[:, None]) & (col < ends[:, None]))
        return torch.cat(logits), torch.cat(visible)

    large, large_visible = score(rows)  # FlyDSL or Triton MFMA
    stacked, stacked_visible = score(256)
    assert torch.equal(large_visible, stacked_visible)
    torch.testing.assert_close(
        stacked[stacked_visible], large[large_visible], rtol=0, atol=1e-5
    )
