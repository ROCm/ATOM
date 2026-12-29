# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 prefill token graphs: the rows of a prefill its sparse
attention impl runs; from the attention builder's side, the deployments that
record them, the dummy prefill a bucket is recorded on and which live
prefills still run eagerly; the EAGLE draft KV pass over a padded middle
chunk; and its attention regions (BF16 and FP8 output) on a padded prefill
against the unpadded one, sparse layers (the impl's kernels replaced by
references) and dense ones.

The impl and the builders are made with ``__new__`` and given only the state
each method reads, so no device is needed: on a host without a usable AITER
(the CPU job) every test runs against its stand-ins."""

import ast
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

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
            base=load("atom.model_ops.base_attention"),
            eagle_proposer=load("atom.spec_decode.eagle_proposer"),
            forward_context=load("atom.utils.forward_context"),
            index_topk=load("atom.model_ops.minimax_m3.index_topk"),
            sparse_attn=load("atom.model_ops.minimax_m3.sparse_attn"),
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
    impl.qkv_chain_codes = {}  # no QKV chain parked: rope_cache runs its own path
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
        forward_vars={
            "positions": SimpleNamespace(gpu=torch.arange(_BUDGET)),
            "slot_mapping": SimpleNamespace(gpu=torch.arange(_BUDGET)),
        },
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
    # And the persistent slots, every row on the pad slot.
    slots = builder.model_runner.forward_vars["slot_mapping"].gpu
    assert attn_metadata.slot_mapping.data_ptr() == slots.data_ptr()
    assert attn_metadata.slot_mapping.shape == (tokens,)
    assert bool((attn_metadata.slot_mapping == -1).all())
    assert bool((slots[tokens:] == torch.arange(tokens, _BUDGET)).all())


def test_a_recording_captures_routes_at_the_slots_a_replay_stages(aa, m):
    """Routed-expert capture inside a token graph: the recording writes the pad
    row alone, and the same writes land a live step's routes once its slots are
    staged in the buffer the recording read."""
    cap = m.load("atom.model_ops.fused_moe.routed_experts_capturer")
    fc = m.load("atom.utils.forward_context")
    builder = _builder(aa)
    attn_metadata, _ = builder.build_for_token_graph_capture(4)
    capturer = cap.RoutedExpertsCapturer(8, num_layers=1, top_k=2, device="cpu")
    layer = SimpleNamespace(
        prefix="mlp.experts",
        top_k=2,
        quant_method=SimpleNamespace(select_experts=lambda layer, x, ids: (x, ids)),
    )
    capturer.bind(layer, 0)
    routes = torch.arange(8, dtype=torch.int32).view(4, 2)
    fc._forward_context = fc.ForwardContext(attn_metadata=attn_metadata)
    try:
        layer.quant_method.select_experts(layer, None, routes)
        assert bool((capturer.buffer[:-1] == cap.UNCAPTURED).all())
        # The replay's step: three tokens, padded to the bucket.
        staged = builder.model_runner.forward_vars["slot_mapping"].gpu
        staged[:4] = torch.tensor([5, 6, 2, -1])
        layer.quant_method.select_experts(layer, None, routes)
    finally:
        fc.reset_forward_context()
    assert torch.equal(capturer.buffer[[5, 6, 2], 0], routes[:3])
    assert bool((capturer.buffer[[0, 1, 3, 4, 7]] == cap.UNCAPTURED).all())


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
        _draft_returns_head_input=False,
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


def _kernels(monkeypatch, m, slots):
    """The cache writes (aiter's fused one, ATOM's Triton one of a top-k
    reusing layer), the index top-k and the sparse attention (BF16 and
    per-token FP8 output) as references. The writes take every row of the
    layer and, as the kernels, write no cache row for a -1 slot; what they
    leave in their outputs for such a row is NaN here, so a pad row that
    reaches the top-k or the attention shows. Those two refuse a launch not
    sized to the rows the metadata covers. The top-k's per-row weight stands
    in for its sparse block table. Fresh buffers come back non-zero, so a row
    nothing wrote shows."""

    def write(qkv, *args, **kwargs):
        position, slot_mapping, k_cache, v_cache, index_cache = args[3], *args[11:15]
        q_out, index_q = args[16], args[17]
        # as aiter: an output row for each row of qkv, a position and a slot
        n = qkv.shape[0]
        assert n == q_out.shape[0] == index_q.shape[0]
        assert n == position.shape[-1] == slot_mapping.shape[0]
        real = slot_mapping >= 0
        q, k, v, iq, ik = (qkv * (position[:, None] + 1)).split(
            [H * D, D, D, D, D], dim=-1
        )
        q_out.copy_(q)
        index_q.copy_(iq)
        q_out[~real] = index_q[~real] = float("nan")
        k_cache.view(-1, D)[slot_mapping[real]] = k[real]
        v_cache.view(-1, D)[slot_mapping[real]] = v[real]
        index_cache[slot_mapping[real]] = ik[real]

    def write_triton(q, k, v, positions, *, k_cache, v_cache, slot_mapping, **kwargs):
        assert q.shape[0] == positions.shape[-1] == slot_mapping.shape[0]
        real = slot_mapping >= 0
        scale = positions[:, None] + 1
        k_cache.view(-1, D)[slot_mapping[real]] = (k * scale)[real]
        v_cache.view(-1, D)[slot_mapping[real]] = (v * scale)[real]
        q_out, k_out = q * scale, k * scale
        q_out[~real] = k_out[~real] = float("nan")
        return q_out, k_out

    def top_k(index_q, *args, **kwargs):
        assert index_q.shape[0] == slots.shape[0]
        return None, index_q.float().sum((-2, -1)), None

    def attend(q, k_cache, v_cache, weight, out):
        assert q.shape[0] == out.shape[0] == weight.shape[0] == slots.shape[0]
        kv = k_cache.view(-1, D)[slots] + v_cache.view(-1, D)[slots]
        # causal over the cache
        out.copy_(q.float() * weight[:, None, None] + kv.cumsum(0)[:, None, :])

    def attend_bf16(q, k_cache, v_cache, *args, sparse_bt, **kwargs):
        attend(q, k_cache, v_cache, sparse_bt, args[-1])

    def attend_fp8(q, k_cache, v_cache, weight, *args, **kwargs):
        # as aiter: q's rows quantized per token, the rows past them FP8 zeros
        # with a unit descale (`quantized_pad_rows`)
        out, scale = args[-2:]
        o = torch.zeros(q.shape)
        attend(q, k_cache, v_cache, weight, o)
        n = q.shape[0]
        scale[:n] = o.abs().amax((-2, -1))[:, None] / torch.finfo(out.dtype).max
        out[:n] = (o / scale[:n, :, None]).to(out.dtype)
        out[n:], scale[n:] = 0, 1

    monkeypatch.setattr(m.attention_mha.aiter, "fused_qknorm_idxrqknorm", write, False)
    writer = m.load("atom.model_ops.triton_fused_qkv_norm_rope_cache")
    monkeypatch.setattr(writer, "triton_fused_norm_rope_cache", write_triton)
    monkeypatch.setattr(m.index_topk, "minimax_m3_index_topk", top_k)
    monkeypatch.setattr(
        m.sparse_attn, "minimax_m3_sparse_attn_prefill_asm", attend_bf16
    )
    monkeypatch.setattr(m.sparse_attn, "sparse_pa_fp8_per_row", attend_fp8)
    monkeypatch.setattr(torch, "empty", lambda *a, **kw: torch.full(*a, 7.0, **kw))
    monkeypatch.setattr(
        torch, "empty_like", lambda t, **kw: torch.full_like(t, 7.0, **kw)
    )


def _model_stub(monkeypatch, m):
    """What `rope_cache` imports at call time, without the model (FlyDSL
    kernels included) or a page-16 cache: the caches pass as they are."""
    model = ModuleType("atom.models.minimax_m3.model")
    model._minimax_m3_cos_sin_cache = lambda *args: None
    monkeypatch.setitem(sys.modules, model.__name__, model)
    monkeypatch.setattr(m.sparse_attn, "to_page16_shuffle", lambda *caches: caches)


def _prefill_metadata(rows):
    """The sparse metadata of one request's ``rows``-token prefill."""
    prefill = SimpleNamespace(
        cu_seqlens_q=None,
        seq_lens=torch.tensor([rows]),
        context_lens=None,
        block_table=torch.zeros(1, 1, dtype=torch.int32),
        max_query_len=rows,
        max_seq_len=rows,
        qo_indptr=torch.arange(rows),
    )
    return SimpleNamespace(prefill=prefill, n_valid_column_per_row=None)


def _step(monkeypatch, m, metadata, layers=1, scheduled=0):
    """A live step's forward context over fresh K/V caches for ``layers``
    layers, a prefill when ``metadata`` has a prefill part."""
    caches = {
        f"layer_{i}": SimpleNamespace(
            k_cache=torch.zeros(16, 1, 1, D),
            v_cache=torch.zeros(16, 1, 1, D),
            k_scale=None,
            v_scale=None,
        )
        for i in range(layers)
    }
    step = SimpleNamespace(
        is_prefill=metadata.prefill is not None,
        is_dummy_run=False,
        scheduled_tokens=scheduled,
    )
    ctx = SimpleNamespace(
        context=step,
        attn_metadata=metadata,
        kv_cache_data=caches,
        tr_graph=None,
        in_hipgraph=False,
        main_stream=None,
    )
    monkeypatch.setattr(m.forward_context, "_forward_context", ctx)
    return ctx


def _layers(monkeypatch, m, impls):
    """``impls`` as the attention layers the ops look up, "0", "1", ..."""
    layers = {str(i): SimpleNamespace(impl=impl) for i, impl in enumerate(impls)}
    compilation = SimpleNamespace(static_forward_context=layers)
    monkeypatch.setattr(
        m.base,
        "get_current_atom_config",
        lambda: SimpleNamespace(compilation_config=compilation),
    )


@pytest.mark.parametrize("fp8_out", [False, True], ids=["bf16_out", "fp8_out"])
@pytest.mark.parametrize("bucket", [5, 8])
def test_a_padded_m3_prefill_attends_and_writes_like_the_eager_one(
    monkeypatch, m, bucket, fp8_out
):
    """M3's attention regions on a prefill padded to its token-graph bucket,
    against the same prefill unpadded, over a layer that selects its top-k
    and one that reuses it: the same output rows (and FP8 descales), zeros
    (unit descales) past them, the same KV and index cache. The cache writes
    take the bucket's rows, the pads on -1 slots; the top-k and the attention
    are sized to the rows the metadata covers. The FP8 output is the op's
    (`unified_attention_fp8`)."""
    base = m.base
    rows, slots = 5, torch.tensor([9, 2, 7, 4, 11])
    _kernels(monkeypatch, m, slots)
    _model_stub(monkeypatch, m)
    impls = [_m3_impl(m.attention_mha), _m3_impl(m.attention_mha)]
    impls[1].skip_index_topk, impls[1].layer_num = True, 1
    impls[0].index_topk_cache_state = impls[1].index_topk_cache_state = {}
    _layers(monkeypatch, m, impls)
    torch.manual_seed(3)
    qkv = torch.randn(bucket, (H + 4) * D)
    qkv[rows:] = 1e4  # pad rows: they must reach neither the output nor a cache
    positions = torch.arange(bucket) + 7

    def run(n):
        metadata = _prefill_metadata(rows)
        # the builder's slot mapping: the step's rows, -1 for the padding
        metadata.slot_mapping = torch.cat([slots, slots.new_full((n - rows,), -1)])
        ctx = _step(monkeypatch, m, metadata, layers=2)
        impls[0].index_cache = torch.zeros(16, D)
        q, k, v, _, _ = qkv[:n].split([H * D, D, D, D, D], dim=-1)
        outs = []
        for layer in ("0", "1"):
            if fp8_out:
                scale = torch.full((n, 1), float("nan"))
                out = base.unified_attention_fp8(
                    q, k, v, positions[:n], layer, qkv[:n], scale
                )
                outs += [out.float(), scale]
            else:
                outs.append(
                    base._attention_region(
                        q, None, k, v, positions[:n], layer, False, qkv[:n]
                    )
                )
        caches = [c for kv in ctx.kv_cache_data.values() for c in vars(kv).values()]
        return outs, [impls[0].index_cache, *caches[:2], *caches[4:6]]

    eager, eager_caches = run(rows)
    padded, padded_caches = run(bucket)

    assert all(out.abs().sum() > 0 for out in eager)
    for got, want in zip(padded, eager):
        assert got.shape == (bucket, *want.shape[1:])
        torch.testing.assert_close(got[:rows], want, rtol=0, atol=0)
        # an output's rows past the metadata's are zeros, a descale's ones
        assert (got[rows:] == (got.shape[1] == 1)).all()
    for got, want in zip(padded_caches, eager_caches):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@pytest.mark.parametrize("step", ["decode", "prefill", "padded prefill"])
def test_the_cache_write_gets_the_layers_tensors_whatever_the_step(
    monkeypatch, m, step
):
    """`rope_cache` asks nothing about the step: a decode step (here with no
    step context at all), a prefill and a padded prefill hand the fused write
    the layer's tensors as they came, every row of them."""
    rows = 8
    impl = _m3_impl(m.attention_mha)
    seen = []
    monkeypatch.setattr(
        m.attention_mha.aiter,
        "fused_qknorm_idxrqknorm",
        lambda *args, **kw: seen.extend(args),
        False,
    )
    _model_stub(monkeypatch, m)
    covered = {"decode": None, "prefill": rows, "padded prefill": 5}[step]
    metadata = _prefill_metadata(covered) if covered else SimpleNamespace(prefill=None)
    metadata.slot_mapping = torch.arange(rows)
    ctx = _step(monkeypatch, m, metadata)
    if step == "decode":
        del ctx.context
    impl.index_cache = torch.zeros(16, D)
    qkv, positions = torch.randn(rows, (H + 4) * D), torch.arange(rows)

    q = impl.rope_cache(None, None, None, qkv, positions, ctx)[0]

    assert seen[0] is qkv and seen[4] is positions
    assert seen[12] is metadata.slot_mapping and seen[19] is metadata.slot_mapping
    assert seen[17].data_ptr() == q.data_ptr() and seen[17].shape == (rows, H * D)
    assert seen[18].shape == (rows, D)


def _dense_impl(monkeypatch, m, backend):
    """M3's dense impl over references of the shared impl's parts: a cache
    write that passes the layer's rows through, and the prefill ``backend``
    the dispatch picks, whose output rows each depend on that row alone. The
    calls of both are kept."""
    shared = m.attention_mha.PagedAttentionImpl
    writes, attends = [], []

    def rope_cache(self, q, k, v, qkv, position, fwd_ctx):
        writes.append(q.shape[0])
        return q, k, v, "k_cache", "v_cache", "k_scale", "v_scale"

    def attend(self, q, k, v, *args):
        attends.append((q, k, v, *args))
        assert q.shape[0] == k.shape[0] == v.shape[0]
        return q * 2 + k.sum((-2, -1), keepdim=True) + v.sum((-2, -1), keepdim=True)

    monkeypatch.setattr(shared, "rope_cache", rope_cache)
    monkeypatch.setattr(shared, backend, attend)
    monkeypatch.setattr(
        shared, "dispatch_backend", lambda self, *args: getattr(self, backend)
    )
    impl = object.__new__(m.attention_mha.MiniMaxM3DenseAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.num_heads, impl.num_kv_heads, impl.head_dim = H, 1, D
    return impl, writes, attends


_DENSE_BACKENDS = ["prefill_attention", "prefill_attention_triton"]


@pytest.mark.parametrize("backend", _DENSE_BACKENDS)
@pytest.mark.parametrize("bucket", [5, 8])
def test_a_padded_m3_prefill_attends_a_dense_layer_on_its_scheduled_rows(
    monkeypatch, m, bucket, backend
):
    """A dense layer of M3 (its original checkpoints have them) through the
    attention region: the shared cache write takes the bucket's rows, the
    shared prefill attention the scheduled ones, and the bucket comes back
    with zeros past them."""
    rows = 5
    impl, writes, attends = _dense_impl(monkeypatch, m, backend)
    _layers(monkeypatch, m, [impl])
    ctx = _step(monkeypatch, m, _prefill_metadata(rows), scheduled=rows)
    qkv = torch.randn(bucket, (H + 2) * D)
    qkv[rows:] = float("nan")  # a pad row must not reach the output
    q, k, v = qkv.split([H * D, D, D], dim=-1)
    positions = torch.arange(bucket) + 7

    def run(n):
        args = q[:n], None, k[:n], v[:n], positions[:n], "0", False, qkv[:n]
        return m.base._attention_region(*args)

    eager, padded = run(rows), run(bucket)

    assert writes == [rows, bucket]
    assert [call[0].shape[0] for call in attends] == [rows, rows]
    assert attends[1][3:] == ("k_cache", "v_cache", "k_scale", "v_scale", ctx)
    assert padded.shape == (bucket, H * D)
    torch.testing.assert_close(padded[:rows], eager, rtol=0, atol=0)
    assert torch.count_nonzero(padded[rows:]) == 0


@pytest.mark.parametrize("backend", _DENSE_BACKENDS)
@pytest.mark.parametrize(
    "scheduled",
    [
        8,  # a prefill with nothing padded
        16,  # a PCP rank's shard of the scheduled rows
        0,  # a rank with nothing scheduled
    ],
)
def test_a_dense_layer_with_nothing_padded_attends_the_rows_it_was_handed(
    monkeypatch, m, backend, scheduled
):
    impl, _, attends = _dense_impl(monkeypatch, m, backend)
    ctx = _step(monkeypatch, m, _prefill_metadata(8), scheduled=scheduled)
    q, k, v = torch.randn(8, H, D), torch.randn(8, 1, D), torch.randn(8, 1, D)
    args = (q, k, v, "k_cache", "v_cache", "k_scale", "v_scale", ctx)

    out = getattr(impl, backend)(*args)

    ((call),) = attends
    assert all(got is want for got, want in zip(call, args, strict=True))
    assert out.shape == q.shape


def test_a_decode_step_runs_a_dense_layer_through_the_shared_impl_alone(m):
    """The dense impl overrides the two prefill backends and nothing else: a
    decode step, which the dispatch never hands them, runs the shared impl's
    own functions."""
    dense = m.attention_mha.MiniMaxM3DenseAttentionImpl
    own = {name for name in vars(dense) if not name.startswith("__")}
    assert own == {*_DENSE_BACKENDS, "_attend_scheduled_rows"}
