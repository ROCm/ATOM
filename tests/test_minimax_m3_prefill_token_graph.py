# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 prefill token graphs: the rows of a prefill its sparse
attention impl runs and the impl its dense layers name; from the attention
builder's side, the deployments that record them, the dummy prefill a bucket
is recorded on and which live prefills still run eagerly; and the EAGLE draft
KV pass over a padded middle chunk.

The impl and the builders are made with ``__new__`` and given only the state
each method reads, so no device is needed: on a host without a usable AITER
(the CPU job) every test runs against its stand-ins."""

import ast
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

_BUDGET = 8192
H, D = 2, 4  # query heads, head dim; one KV head and one index head


@pytest.fixture(scope="module")
def m():
    """The modules under test, kept for the module's tests; on a host without
    a usable AITER (the CPU job) against its stand-ins."""
    with atom_without_aiter() as load:
        yield SimpleNamespace(
            load=load,
            attention_mha=load("atom.model_ops.attention_mha"),
            eagle_proposer=load("atom.spec_decode.eagle_proposer"),
        )


def _m3_impl(attention_mha):
    """M3's sparse attention impl with what its prefill reads, over an FP8 KV
    cache and an FP8 index cache."""
    impl = object.__new__(attention_mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.num_heads, impl.num_kv_heads, impl.head_dim, impl.scale = H, 1, D, 1.0
    impl.num_idx_heads, impl.index_q_size, impl.index_head_dim = 1, D, D
    impl.kv_cache_dtype, impl.index_cache_dtype = "fp8", "fp8"
    impl.skip_index_topk, impl.indexer_cp_group = False, None
    impl.topk = impl.init_blocks = impl.local_blocks = 1
    impl.index_topk_cache_state = impl._index_q = impl._index_q_cache_key_info = None
    impl._select_page_kwargs, impl.layer_num, impl.sparse_layer_ordinal = {}, 0, 0
    norm = SimpleNamespace(weight=None, variance_epsilon=1e-6)
    impl.q_norm = impl.k_norm = impl.index_q_norm = impl.index_k_norm = norm
    impl.rotary_emb = SimpleNamespace(rotary_dim=D)
    return impl


@pytest.mark.parametrize("index_cache", ["fp8", "fp4"])
def test_a_prefill_runs_the_rows_its_metadata_covers(m, index_cache):
    """Of the rows a prefill hands the layer, the ones its sparse metadata
    covers: fewer on a prefill padded to a token-graph bucket. A PCP rank's
    rows are a shard of the covered ones and all run; no FP4 cache runs
    there."""
    impl = _m3_impl(m.attention_mha)
    impl.index_cache_dtype = index_cache
    q = torch.zeros(8, 1)
    assert impl._metadata_rows(q, 5) == 5
    assert impl._metadata_rows(q, 8) == 8
    if index_cache == "fp8":
        assert impl._metadata_rows(q[:5], 8) == 5
    else:
        with pytest.raises(AssertionError):
            impl._metadata_rows(q[:5], 8)


def _source(path, *names):
    """The named top-level definitions of a module that cannot be imported
    here (the model needs FlyDSL, the vLLM plugin vLLM), parsed from source."""
    tree = ast.parse((Path(__file__).parents[1] / path).read_text())
    named = [n for n in tree.body if getattr(n, "name", None) in names]
    assert len(named) == len(names)
    return named


def test_m3_records_its_prefill_buckets_apart_from_its_decode_ones():
    """A prefill bucket and a decode one can hold the same token count, and
    the MoE picks its kernel by phase."""
    (model,) = _source("atom/models/minimax_m3/model.py", "MiniMaxM3Model")
    assert "token_graph(per_phase=True)" in map(ast.unparse, model.decorator_list)


def test_m3_dense_layers_name_their_impl_and_vllm_keeps_its_own(monkeypatch, m):
    """A dense layer of the model names M3's dense impl, and under vLLM that
    still maps to vLLM's dense layer, the sparse impl to its sparse one."""
    (model,) = _source("atom/models/minimax_m3/model.py", "MiniMaxM3Attention")
    impls = [
        kw.value.id for n in ast.walk(model) for kw in getattr(n, "keywords", ())
        if kw.arg == "impl_cls"
    ]  # fmt: skip
    assert impls == ["MiniMaxM3DenseAttentionImpl"]

    vllm_layers = SimpleNamespace(
        MiniMaxM3DenseAttentionForVllm=object(),
        MiniMaxM3SparseAttentionForVllm=object(),
    )
    monkeypatch.setitem(
        sys.modules, "atom.plugin.vllm.attention.minimax_m3_attnetion", vllm_layers
    )
    names = "_is_minimax_m3_model", "_minimax_m3_attention_cls_for_vllm"
    scope = {"_MINIMAX_M3_MODEL_TYPES": {"minimax_m3"}}
    body = _source("atom/plugin/vllm/attention/layer.py", *names)
    code = compile(ast.Module(body, []), "layer.py", "exec")
    exec(code, scope)  # noqa: S102 - only AST nodes from this repository's source
    config = SimpleNamespace(hf_config=SimpleNamespace(model_type="minimax_m3"))
    mha = m.attention_mha
    dense = {"rotary_emb": 1, "q_norm": 1, "k_norm": 1}

    def mapped(**kwargs):
        return scope["_minimax_m3_attention_cls_for_vllm"](config, kwargs)

    assert mapped(**dense) is vllm_layers.MiniMaxM3DenseAttentionForVllm
    assert (
        mapped(**dense, impl_cls=mha.MiniMaxM3DenseAttentionImpl)
        is vllm_layers.MiniMaxM3DenseAttentionForVllm
    )
    assert (
        mapped(impl_cls=mha.SparseMHAPagedAttentionImpl)
        is vllm_layers.MiniMaxM3SparseAttentionForVllm
    )
    assert mapped(**dense, impl_cls=mha.PagedAttentionImpl) is None


@pytest.fixture
def aa(m):
    return m.load("atom.model_ops.attentions.aiter_attention")


def _builder(aa, sparse=True, dp=1, sp=1, pcp=1):
    builder = aa.AiterAttentionMetadataBuilder.__new__(aa.AiterAttentionMetadataBuilder)
    builder._has_sparse_attention = sparse
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            parallel_config=SimpleNamespace(data_parallel_size=dp),
            sequence_parallel_size=sp,
            prefill_context_parallel_size=pcp,
            max_num_batched_tokens=_BUDGET,
        ),
        forward_vars={"positions": SimpleNamespace(gpu=torch.arange(_BUDGET))},
    )
    return builder


@pytest.mark.parametrize(
    "builder, enabled",
    [
        ({}, True),
        ({"dp": 2}, False),
        ({"sp": 2}, False),
        ({"pcp": 2}, False),
        # Every other model this builder serves has no sparse attention.
        ({"sparse": False}, False),
    ],
)
def test_token_graphs_are_on_for_m3_outside_dp_sp_and_pcp(aa, builder, enabled):
    assert _builder(aa, **builder).supports_token_graph is enabled


@pytest.mark.parametrize("tokens", [1, 256, _BUDGET])
def test_a_bucket_records_on_a_dummy_prefill_of_its_height(aa, tokens):
    builder = _builder(aa)
    attn_metadata, context = builder.build_for_token_graph_capture(tokens)

    assert context.is_prefill and context.is_dummy_run
    assert (context.scheduled_bs, context.running_bs) == (1, 1)
    assert (context.scheduled_tokens, context.running_tokens) == (tokens, tokens)
    assert (attn_metadata.max_seqlen_q, attn_metadata.max_seqlen_k) == (
        tokens,
        tokens,
    )
    # The recording reads the persistent positions a live step fills.
    buffer = builder.model_runner.forward_vars["positions"].gpu
    assert context.positions.data_ptr() == buffer.data_ptr()
    assert context.positions.shape == (tokens,) and not context.positions.any()


@pytest.mark.parametrize("tokens", [0, _BUDGET + 1])
def test_a_bucket_outside_the_token_budget_is_refused(aa, tokens):
    message = f"bucket {tokens} is outside \\(0, max_num_batched_tokens={_BUDGET}]"
    with pytest.raises(ValueError, match=message):
        _builder(aa).build_for_token_graph_capture(tokens)


@pytest.mark.parametrize(
    "enabled, prefill_tokens, images, eager",
    [
        (True, 512, {7: {"pixel_values": None}}, True),
        (True, 512, {}, False),
        # Decode and a builder without token graphs keep the base answer.
        (True, 0, {7: {"pixel_values": None}}, False),
        (False, 512, {7: {"pixel_values": None}}, False),
    ],
)
def test_a_prefill_carrying_images_stays_eager(
    aa, enabled, prefill_tokens, images, eager
):
    batch = SimpleNamespace(
        total_tokens_num_prefill=prefill_tokens, multimodal_data=images
    )
    assert _builder(aa, sparse=enabled).step_needs_eager(batch) is eager


@pytest.mark.parametrize("padding", [0, 5])
@pytest.mark.parametrize("mrope", [False, True])
def test_a_padded_middle_chunk_drafts_its_scheduled_rows(
    monkeypatch, m, padding, mrope
):
    """EAGLE's draft KV pass on a pure middle chunk: a token-graph replay
    hands it the whole bucket's hidden rows and positions, and the draft
    model gets the chunk's scheduled rows of each."""
    eagle_proposer = m.eagle_proposer
    tokens, anchor = 3, torch.tensor([99])
    positions = torch.arange(tokens + padding) + 16
    if mrope:
        positions = positions + torch.tensor([[0], [20], [40]])
    hidden = torch.randn(tokens + padding, 4)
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
        seen.append((input_ids.clone(), positions, hidden_states))

    drafter = SimpleNamespace(
        model=draft_model,
        prepare_inputs=lambda _: torch.tensor([tokens - 1]),
        aux_for=lambda _: None,
        runner=SimpleNamespace(
            tokenID_processor=SimpleNamespace(
                input_ids=SimpleNamespace(gpu=torch.arange(tokens + padding + 1))
            )
        ),
    )
    eagle_proposer.EagleProposer.compute_draft_kv(drafter, positions, hidden, [99])

    ((input_ids, draft_positions, draft_hidden),) = seen
    assert input_ids.tolist() == [1, 2, 99]  # the stream shifted by one, the anchor
    torch.testing.assert_close(draft_positions, positions[..., :tokens] + 1)
    torch.testing.assert_close(draft_hidden, hidden[:tokens])
    assert not context.is_draft
