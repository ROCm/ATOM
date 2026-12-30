# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS (CPU): MiniMax-M3's last layer on the rows a prefill's LM head reads.

* the op against the same layer on every row, over references of the cache write, the block selection and the
  attention: two requests whose prompts take two steps, a third that joins on the second, a token-graph bucket's
  padding, a padded decode batch;
* what each kind of step runs, and what a token graph recorded on a dummy step replays;
* one compiled forward for prefill and decode;
* who switches it off, when the model is built and later.

The kernels are ``test_minimax_m3_last_layer_rows_gpu.py``'s.
"""

import contextlib
import sys
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from aiter_stub import atom_under_stubs

with atom_under_stubs() as _load:
    mm = _load("atom.models.minimax_m3.model")
    lr = _load("atom.model_ops.minimax_m3.last_rows")
    mha = _load("atom.model_ops.attention_mha")
    index_topk = _load("atom.model_ops.minimax_m3.index_topk")
    nvfp4 = _load("atom.model_ops.minimax_m3.sparse_attn_nvfp4")
    sparse_attn = _load("atom.model_ops.minimax_m3.sparse_attn")
    fc = _load("atom.utils.forward_context")
    region_graph = _load("atom.utils.region_graph")
    rollout = _load("atom.rollout.model_runner_ext")

BLOCK, PAGES, TOPK = 128, 12, 2
HEADS, KV_HEADS, D, HIDDEN = 4, 2, 32, 24
WIDTHS = [HEADS * D, KV_HEADS * D, KV_HEADS * D, KV_HEADS * D, D]
MAX_LEN, NAME = 1024, "model.layers.1.last_rows"


# ------------------------------------------------------------------ the layer over reference kernels


def _select(index_q, keys, table, reqs, lens):
    """The selectors' reference: each row's TOPK blocks by their best visible index key, -1 past its own."""
    ids = torch.full((KV_HEADS, len(lens), TOPK), -1)
    for r, (req, n) in enumerate(zip(reqs, lens)):
        blocks = -(-n // BLOCK)
        if blocks:
            seen = keys[table[req, :blocks].long()].flatten(0, 1)[:n]
            score = torch.full((KV_HEADS, blocks * BLOCK), -torch.inf)
            score[:, :n] = index_q[r] @ seen.T
            best = score.view(KV_HEADS, blocks, BLOCK).amax(-1)
            ids[:, r, : min(TOPK, blocks)] = best.topk(min(TOPK, blocks)).indices
    return ids, reqs, lens


def _attend(q, k, v, ids, table, reqs, lens):
    """The attentions' reference: each row over the visible tokens of its blocks."""
    out, group = torch.zeros_like(q), HEADS // KV_HEADS
    for r, (req, n) in enumerate(zip(reqs, lens)):
        for h in range(KV_HEADS):
            blocks = ids[h, r][ids[h, r] >= 0]
            tokens = (blocks[:, None] * BLOCK + torch.arange(BLOCK)).flatten()
            tokens = tokens[tokens < n]
            at = table[req, tokens // BLOCK].long(), h, tokens % BLOCK
            heads = slice(h * group, (h + 1) * group)
            out[r, heads] = (q[r, heads] @ k[at].T).softmax(-1) @ v[at]
    return out


def _topk_prefill(index_q, keys, table, cu, seq_lens, prefix_lens, *args, **kwargs):
    counts = cu.diff().tolist()
    reqs = [i for i, n in enumerate(counts) for _ in range(n)]
    lens = [p + j + 1 for p, n in zip(prefix_lens.tolist(), counts) for j in range(n)]
    assert index_q.shape[0] == len(lens)
    return _select(index_q, keys, table, reqs, lens)


def _topk_decode(index_q, keys, table, seq_lens, max_seq_len, *args, **kwargs):
    # the bound every decode graph selects under, and one query a request
    assert max_seq_len == MAX_LEN and kwargs["max_query_len"] == 1
    assert index_q.shape[0] == table.shape[0] == seq_lens.shape[0]
    return _select(index_q, keys, table, range(len(seq_lens)), seq_lens.tolist())


def _impl():
    """The sparse attention impl on the NVFP4 pool's path, its kernels the references."""
    impl = object.__new__(mha.SparseMHAPagedAttentionImpl)
    torch.nn.Module.__init__(impl)
    impl.num_heads, impl.num_kv_heads, impl.head_dim, impl.scale = HEADS, KV_HEADS, D, 1
    impl.num_idx_heads, impl.index_head_dim, impl.topk = KV_HEADS, D, TOPK
    impl.kv_cache_dtype, impl.index_cache_dtype = "fp8", "v4g_fp4"
    impl.kv_format, impl.kv_nvfp4, impl.layer_num = "nvfp4", True, 1
    impl.index_scale = impl.indexer_cp_group = impl.index_topk_cache_state = None
    impl.skip_index_topk, impl.init_blocks, impl.local_blocks = False, 0, 0
    impl.fused_qkv_linear = None
    impl.index_cache = torch.zeros(PAGES, BLOCK, D)
    impl.k = torch.zeros(PAGES, KV_HEADS, BLOCK, D)
    impl.v = torch.zeros_like(impl.k)
    impl._prefill_score_reserve = lambda: None

    def rope_cache(self, q, k, v, qkv, positions, fwd_ctx):
        slots = self._sparse_metadata(fwd_ctx).slot_mapping
        # every projection turned by the row's own position
        parts = (qkv * (1 + positions[:, None] / 100).cos()).split(WIDTHS, dim=-1)
        q, k, v, index_q, index_k = parts
        page, at = slots[slots >= 0] // BLOCK, slots[slots >= 0] % BLOCK
        for cache, x in ((self.k, k), (self.v, v)):
            cache[page, :, at] = x[slots >= 0].view(-1, KV_HEADS, D)
        self.index_cache[page, at] = index_k[slots >= 0]
        self._stash_index_q(index_q, len(slots), index_q.dtype, index_q.device)
        return q.view(-1, HEADS, D), k, v, self.k, self.v, None, None

    def attention(self, q, k, ks, v, vs, ids, table, req, seq, page_table, **kwargs):
        out = _attend(q, k, v, ids, table, *page_table)
        if kwargs["quantized_output"] is not None:
            # the rows past the attended ones pad the pass
            kwargs["quantized_output"].zero_()[: len(out)] = out
            kwargs["output_scale"].fill_(1)
        return out

    impl.rope_cache = MethodType(rope_cache, impl)
    impl._nvfp4_attention = MethodType(attention, impl)
    return impl


class _FeedForward:
    """The decoder layer's part behind its attention, and what the MoE would read of the step."""

    def __init__(self, attn):
        self.self_attn, self.seen = attn, []

    def feed_forward(self, x, residual):
        count = fc.pass_scheduled_tokens_gpu(x.shape[0])
        self.seen.append((x.shape[0], None if count is None else count.tolist()))
        return (x + residual).sigmoid() * 3, x + residual


def _last_layer(seed=0, mxfp8_out=False):
    """`LastLayer` over the real attention module's methods and the reference kernels."""
    g = torch.Generator().manual_seed(seed)
    attn = object.__new__(mm.MiniMaxM3SparseAttention)
    torch.nn.Module.__init__(attn)
    impl = _impl()
    attn.q_size, attn.kv_size, attn.index_q_size = WIDTHS[0], WIDTHS[1], WIDTHS[3]
    attn.idx_head_dim, attn.num_idx_heads = D, KV_HEADS
    attn.fused_qkv_chain = attn.attn_qout = attn.fast_oproj = False
    attn.sparse_pa_mxfp8_out = mxfp8_out
    w_qkv, w_o = torch.randn(HIDDEN, sum(WIDTHS), generator=g), torch.randn(
        HEADS * D, 24, generator=g
    )
    attn.project_qkv = lambda x, x_scale=None: x @ w_qkv / 5

    def every_row(q, k, v, positions, q_scale=None, qkv=None):
        return impl.forward_impl(q, k, v, position=positions, q_scale=q_scale, qkv=qkv)

    attn.attn = MagicMock(side_effect=every_row, impl=impl)
    attn.o_proj = lambda x, scale=None: x.float() @ w_o / 20
    return lr.LastLayer(_FeedForward(attn), _final_norm, MAX_LEN)


def _final_norm(x, residual):
    """The normed rows and the residual stream."""
    return x.cos() + residual, x * 0.5 - residual


@pytest.fixture(autouse=True)
def _references(monkeypatch):
    # what the attention imports when it runs, after the stand-ins are gone
    for module in (index_topk, nvfp4, sparse_attn):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setattr(index_topk, "minimax_m3_index_topk", _topk_prefill)
    monkeypatch.setattr(index_topk, "minimax_m3_index_topk_decode", _topk_decode)
    monkeypatch.setattr(nvfp4, "reads_page_table", lambda: True)
    monkeypatch.setattr(
        sparse_attn, "build_n_valid_column_per_row", lambda *a, **k: None
    )


# ------------------------------------------------------------------ steps

PROMPTS = (700, 420, 140)
TABLE = [[7, 2, 9, 0, 5, 10], [4, 11, 3, 8, 0, 0], [1, 6, 0, 0, 0, 0]]
TABLE = torch.tensor(TABLE, dtype=torch.int32)
# (request, first token, one past the last) of each step: nobody ends a prompt in the first
MIDDLE = ((0, 0, 500), (1, 0, 300))
LAST = ((0, 500, 700), (1, 300, 420), (2, 0, 140))
TEXT = [
    torch.randn(n, HIDDEN, generator=torch.Generator().manual_seed(n)) for n in PROMPTS
]


def _step(monkeypatch, chunks, running_bs=4, pad=0, finals=None, **context):
    """The forward context and the layer's input of a prefill step as the attention builder lays it out: the
    per-request arrays padded to ``running_bs`` with empty requests, the rows to a token-graph bucket.
    """
    reqs, starts, ends = zip(*chunks)
    counts = torch.tensor(
        [e - s for s, e in zip(starts, ends)] + [0] * (running_bs - len(reqs))
    )
    rows, bs = int(counts.sum()), len(reqs)
    positions = torch.cat([torch.arange(s, e) for _, s, e in chunks])
    table = torch.full(
        (running_bs, TABLE.shape[1]), 99, dtype=torch.int32
    )  # a pad's pages: never read
    table[:bs] = TABLE[list(reqs)]
    of = torch.arange(running_bs).repeat_interleave(counts)
    slots = table[of, positions // BLOCK].long() * BLOCK + positions % BLOCK
    lens = torch.tensor(list(ends) + [0] * (running_bs - bs), dtype=torch.int32)
    cu = torch.cat([torch.zeros(1), counts.cumsum(0)]).to(torch.int32)
    md = fc.AttentionMetaData(
        cu_seqlens_q=cu,
        context_lens=lens,
        block_tables=table,
        slot_mapping=torch.nn.functional.pad(slots, (0, pad), value=-1),
    )
    md.sparse_attention_metadata = sparse_attn.MiniMaxM3SparseMetadata(
        seq_lens=lens[:bs],
        max_seq_len=max(ends),
        slot_mapping=md.slot_mapping,
        num_prefills=bs,
        prefill=sparse_attn.MiniMaxM3SparsePrefillMetadata(
            qo_indptr=torch.arange(rows),
            cu_seqlens_q=cu[: bs + 1],
            seq_lens=lens[:bs],
            context_lens=torch.tensor(starts, dtype=torch.int32),
            block_table=table[:bs],
            max_query_len=int(counts.max()),
            max_seq_len=max(ends),
        ),
    )
    finals = sum(e == PROMPTS[r] for r, _, e in chunks) if finals is None else finals
    sync = SimpleNamespace(max_final_requests_across_dp=finals)
    ctx = fc.ForwardContext(
        attn_metadata=md,
        context=fc.Context(
            **{
                "positions": positions,
                "is_prefill": True,
                "scheduled_bs": bs,
                "running_bs": running_bs,
                "running_tokens": rows + pad,
                "forward_mode": SimpleNamespace(sync=sync),
                **context,
            }
        ),
    )
    monkeypatch.setattr(fc, "_forward_context", ctx)
    x = torch.cat(
        [TEXT[r][s:e] for r, s, e in chunks] + [torch.full((pad, HIDDEN), 1e3)]
    )
    return (
        torch.nn.functional.pad(positions, (0, pad)),
        x,
        None,
        x.flip(-1),
        cu[1 : bs + 1].long() - 1,
    )


def _caches(last):
    impl = last.layer.self_attn.attn.impl
    return impl.k, impl.v, impl.index_cache


# ------------------------------------------------------------------ the rows and what they compute


def test_the_rows_are_each_requests_last_one(monkeypatch):
    _step(monkeypatch, LAST, running_bs=6)
    rows = lr.logit_rows(fc.get_forward_context(), MAX_LEN, KV_HEADS)
    assert (
        rows.index.tolist() == [199, 319, 459, 459, 459, 459]
        and rows.index.dtype == torch.int64
    )
    assert rows.count == 3
    decode = rows.metadata.decode
    assert rows.metadata.prefill is None and not rows.metadata.qkv_chain
    assert decode.max_query_len == 1 and rows.metadata.max_seq_len == MAX_LEN
    assert decode.seq_lens.tolist() == [700, 420, 140, 0, 0, 0]
    assert (
        torch.equal(decode.block_table[:3], TABLE) and decode.block_table.shape[0] == 6
    )


def test_a_step_that_ends_no_prompt_has_none(monkeypatch):
    _step(monkeypatch, MIDDLE)
    assert lr.logit_rows(fc.get_forward_context(), MAX_LEN, KV_HEADS) is None
    # a step without the scheduler's shape decision keeps them
    _step(monkeypatch, MIDDLE, forward_mode=None)
    rows = lr.logit_rows(fc.get_forward_context(), MAX_LEN, KV_HEADS)
    assert rows.index.tolist() == [499, 799, 799, 799]


@pytest.mark.parametrize("mxfp8_out", [False, True])
@pytest.mark.parametrize("running_bs, pad", [(3, 0), (4, 0), (8, 31)])
def test_the_logit_rows_equal_the_every_row_layers(
    monkeypatch, running_bs, pad, mxfp8_out
):
    """Two steps of three prompts: the caches a later step (another request's prefix hit, a decode) reads are the
    every-row layer's, and so are the rows the LM head takes."""
    last, every = _last_layer(mxfp8_out=mxfp8_out), _last_layer()
    every.every_row = True
    if mxfp8_out:  # the reference attention rounds its output into the codes
        to_codes = every.layer.self_attn.o_proj
        fp8 = mha.aiter.dtypes.fp8
        every.layer.self_attn.o_proj = lambda x: to_codes(x.to(fp8))
    for chunks in (MIDDLE, LAST):
        *args, head = _step(monkeypatch, chunks, running_bs, pad)
        got, want = last.forward(*args), every.forward(*args)
        assert got.shape == want.shape and got.dtype == want.dtype
        for a, b in zip(_caches(last), _caches(every)):
            assert torch.equal(a, b) and a.any()
    torch.testing.assert_close(got[head], want[head])
    # the first step ran no MoE at all; the second a decode batch of rows, its real ones counted
    assert last.layer.seen == [(running_bs, [3])]
    assert [rows for rows, _ in every.layer.seen] == [800 + pad, 460 + pad]
    # and the step's own row counts are back
    assert fc.get_forward_context().context.running_tokens == 460 + pad


def test_a_pad_writes_no_row(monkeypatch):
    """A padded decode batch repeats the last request's row, computed over an empty context."""
    last = _last_layer()
    *args, head = _step(monkeypatch, LAST, running_bs=8)
    monkeypatch.setattr(lr, "region_output", lambda shape, **kw: torch.full(shape, 7.0))
    got = last.forward(*args)
    rest = torch.ones(len(got), dtype=torch.bool)
    rest[head] = False
    assert (got[rest] == 7).all() and (got[head] != 7).any(-1).all()


def test_an_mxfp8_qkv_input_reaches_the_cache_write_with_its_scales(monkeypatch):
    """ATOM_M3_FUSED_QKV_CHAIN: the QKV GEMM is the cache write's, as in the attention's own op."""
    last, seen = _last_layer(), []
    attn = last.layer.self_attn
    attn.fused_qkv_chain, attn.qkv_proj = True, None
    monkeypatch.setattr(mm, "_linear_consumes_mxfp8", lambda linear: True)
    impl = attn.attn.impl
    impl._index_q = None

    def rope_cache(q, k, v, qkv, positions, fwd_ctx):
        seen.append((tuple(q.shape), qkv, impl._fused_x_scale))
        return q, k, v, None, None, None, None

    impl.rope_cache = rope_cache
    positions, x, _, residual, _ = _step(monkeypatch, MIDDLE)
    codes, scales = x.to(torch.float8_e4m3fn), torch.ones(len(x), 1)
    last.forward(positions, codes, scales, residual)
    ((shape, qkv, x_scale),) = seen
    assert shape == (800, HEADS, D) and qkv is codes and x_scale is scales


# ------------------------------------------------------------------ the kinds of steps


@pytest.mark.parametrize("step", ["decode", "draft", "every row"])
def test_other_steps_make_the_layers_own_calls(monkeypatch, step):
    last = _last_layer()
    calls = []
    attn = MagicMock(
        side_effect=lambda **kw: calls.append(sorted(kw)) or kw["hidden_states"]
    )
    last.layer.self_attn = attn
    last.every_row = step == "every row"
    context = {"decode": {"is_prefill": False}, "draft": {"is_draft": True}}.get(
        step, {}
    )
    positions, x, scale, residual, _ = _step(monkeypatch, LAST, **context)
    got = last.forward(positions, x, scale, residual)
    assert calls == [["hidden_states", "hidden_states_scale", "positions"]]
    assert last.layer.seen == [(460, None)] and not attn.attend_rows.called
    torch.testing.assert_close(got, ((x + residual).sigmoid() * 3).cos() + x + residual)


def test_a_dummy_prefill_runs_nothing(monkeypatch):
    last = _last_layer()
    last.layer.self_attn = MagicMock()
    *args, _ = _step(monkeypatch, LAST, is_dummy_run=True)
    got = last.forward(*args)
    assert got.shape == args[-1].shape and not got.any()
    assert not last.layer.self_attn.mock_calls and not last.layer.seen


def _register(monkeypatch, last):
    static = SimpleNamespace(static_forward_context={NAME: last})
    config = SimpleNamespace(compilation_config=static)
    monkeypatch.setattr(lr, "get_current_atom_config", lambda: config)


@pytest.mark.parametrize("direct", [False, True])
def test_a_token_graph_recorded_on_a_dummy_step_serves_every_step(monkeypatch, direct):
    """The region is recorded once a bucket, on a dummy prefill, and replayed on live ones (`_step`'s contexts)
    over the recording's own tensors: whatever step runs, its rows land where the LM head reads.
    """
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", "1" if direct else "0")
    monkeypatch.setattr(region_graph._Recorder, "begin", lambda self: None)
    monkeypatch.setattr(region_graph._Recorder, "end", lambda self: None)
    monkeypatch.setattr(region_graph, "weak_ref_tensor", lambda t: t)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda *a, **k: None)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: contextlib.nullcontext())
    last, every = _last_layer(), _last_layer()
    every.every_row = True
    _register(monkeypatch, last)
    bucket = 900
    inputs = [
        torch.zeros(bucket, dtype=torch.int64),
        torch.zeros(bucket, HIDDEN),
        None,
        torch.zeros(bucket, HIDDEN),
    ]

    _step(monkeypatch, LAST, is_dummy_run=True)
    recorder = region_graph._Recorder(pool=None)
    monkeypatch.setattr(region_graph._local, "recorder", recorder, raising=False)
    output = lr.minimax_m3_last_layer(*inputs, NAME)
    monkeypatch.setattr(region_graph._local, "recorder", None)
    assert output.shape == (bucket, HIDDEN) and not last.layer.seen
    (replay,) = [s for s in recorder._steps if isinstance(s, region_graph._EagerStep)]

    for chunks in (MIDDLE, LAST):
        rows = sum(e - s for _, s, e in chunks)
        *args, head = _step(monkeypatch, chunks, pad=bucket - rows)
        for held, live in zip(inputs, args):
            if held is not None:
                held.copy_(live)
        replay()
        want = every.forward(*args)
        for a, b in zip(_caches(last), _caches(every)):
            assert torch.equal(a, b)
    torch.testing.assert_close(output[head], want[head])
    assert last.layer.seen == [(4, [3])]


def _decode_step(monkeypatch):
    """A token behind each prompt, one decode batch."""
    positions = torch.tensor(PROMPTS)
    page = TABLE[torch.arange(3), positions // BLOCK].long()
    md = fc.AttentionMetaData(slot_mapping=page * BLOCK + positions % BLOCK)
    md.sparse_attention_metadata = sparse_attn.make_sparse_decode_metadata(
        seq_lens=(positions + 1).int(),
        block_table=TABLE,
        slot_mapping=md.slot_mapping,
        max_seq_len=MAX_LEN,
        num_idx_heads=KV_HEADS,
    )
    context = fc.Context(positions, scheduled_bs=3, running_bs=3, running_tokens=3)
    ctx = fc.ForwardContext(attn_metadata=md, context=context)
    monkeypatch.setattr(fc, "_forward_context", ctx)
    g = torch.Generator().manual_seed(9)
    return positions, torch.randn(3, HIDDEN, generator=g), slice(None)


class _Part(torch.nn.Module):
    """A norm, an MLP or an earlier layer's attention: each row on its own."""

    qkv_proj = gate_up_proj = None

    def forward(self, x=None, positions=None, hidden_states=None, **kwargs):
        return (hidden_states if x is None else x).sin() * 1.5


class _Model(torch.nn.Module):
    """Two of the model's decoder layers under its own forward, their parts plain modules but for the last layer's
    attention (`_last_layer`'s)."""

    forward = mm.MiniMaxM3Model.forward
    _final_norm = mm.MiniMaxM3Model._final_norm

    def __init__(self):
        super().__init__()
        attention = _last_layer().layer.self_attn
        attention.qkv_proj = None
        self.layers = torch.nn.ModuleList()
        for part in (_Part(), attention):
            layer = _decoder_layer(is_moe_layer=False, fly_norm=False)
            layer.input_ar_mxfp8 = layer.post_attention_ar_mxfp8 = False
            layer._ep_tail_norm = layer.input_reduced = layer.first_norm_mxfp8 = False
            layer.self_attn, layer.mlp = part, _Part()
            layer.input_layernorm, layer.post_attention_layernorm = _Part(), _Part()
            self.layers.append(layer)
        self.norm, self.norm_input_reduced = _Part(), False
        self.start_layer, self.end_layer, self.sp_ar = 0, 2, False
        self.aux_hidden_state_layers = ()


def test_the_model_compiled_once_serves_prefill_and_decode(monkeypatch):
    """torch.compile traces the model's forward once, on the warmup's dummy prefill, into one graph that ends in the
    op, a split point of the piecewise backend. That code then serves every step."""
    op = torch.ops.aiter.minimax_m3_last_layer
    assert op.spliting_op is True
    rank = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(mm, "get_pp_group", lambda: rank)
    monkeypatch.setattr(mm, "_enable_tbo", lambda: False)
    monkeypatch.setattr(
        mm,
        "fused_allreduce_gemma_rms_norm",
        lambda x, residual, norm, reduced=False: (norm(x + residual), x + residual),
    )
    model, plain = _Model(), _Model()
    model.layers[1].last_rows = NAME
    _register(monkeypatch, lr.LastLayer(model.layers[1], model._final_norm, MAX_LEN))
    traced = []

    def backend(gm, example_inputs):
        traced.append([n.target for n in gm.graph.nodes if n.op == "call_function"])
        return gm

    compiled = torch.compile(model, backend=backend, dynamic=True, fullgraph=True)
    cpu = torch.library.Library("aiter", "IMPL")  # the op is registered for the GPU
    cpu.impl("minimax_m3_last_layer", lr.minimax_m3_last_layer, "CPU")
    try:
        positions, x, *_ = _step(monkeypatch, LAST, is_dummy_run=True)
        assert not compiled(None, positions, inputs_embeds=x).any()
        for step in ("middle", "last", "decode"):
            if step == "decode":
                positions, x, head = _decode_step(monkeypatch)
            else:
                chunks = MIDDLE if step == "middle" else LAST
                positions, x, _, _, head = _step(monkeypatch, chunks)
            got = compiled(None, positions, inputs_embeds=x)
            want = plain(None, positions, inputs_embeds=x)
            if step != "middle":
                torch.testing.assert_close(got[head], want[head])
    finally:
        cpu._destroy()
    assert len(traced) == 1 and traced[0][-1] in (op, op.default)


# ------------------------------------------------------------------ who switches it off


def _config(**changes):
    return SimpleNamespace(
        **{
            "speculative_config": None,
            "tensor_parallel_size": 1,
            "pipeline_parallel_size": 1,
            "prefill_context_parallel_size": 1,
            "sequence_parallel_size": 1,
            "decode_context_parallel_size": 1,
            "index_cache_shards": 1,
            "parallel_config": SimpleNamespace(data_parallel_size=1),
            "enable_dp_attention": False,
            "enable_expert_parallel": False,
            "eplb_enable": False,
            "fake_eplb": False,
            "enable_tbo": False,
            "enable_tbo_decode": False,
            "enable_mixed_prefill_decode": False,
            "enable_rapidserve": False,
            "kv_cache_block_size": 128,
            "max_model_len": MAX_LEN,
            "compilation_config": SimpleNamespace(static_forward_context={}),
            **changes,
        }
    )


def _decoder_layer(impl=None, attn=None, **changes):
    layer = object.__new__(mm.MiniMaxM3DecoderLayer)
    torch.nn.Module.__init__(layer)
    kept = {"kv_format": "nvfp4", "index_cache_dtype": "v4g_fp4", **(impl or {})}
    inner = SimpleNamespace(per_token_fp8_out=False, impl=SimpleNamespace(**kept))
    layer.self_attn = SimpleNamespace(
        **{
            "is_indexed_sparse_attention": True,
            "skip_index_topk": False,
            "attn": inner,
            **(attn or {}),
        }
    )
    layer.is_moe_layer, layer.tp1 = True, False
    layer.dense_seam = layer.prev_tp_small_block = None
    for name, value in changes.items():
        setattr(layer, name, value)
    return layer


def _bound(config=None, layer=None, switch=True, monkeypatch=None):
    """The model's `_bind_last_rows` over two layers: the model, or None where it kept the plain path."""
    monkeypatch.setenv("ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS", "1" if switch else "0")
    config = config or _config()
    model = SimpleNamespace(
        layers=[_decoder_layer(), layer or _decoder_layer()],
        start_layer=0,
        end_layer=2,
        _final_norm=lambda x, res: (x, res),
    )
    for method in ("compute_every_row", "_last_rows_op"):
        setattr(model, method, MethodType(getattr(mm.MiniMaxM3Model, method), model))
    monkeypatch.setattr(mm, "get_current_atom_config", lambda: config)
    mm.MiniMaxM3Model._bind_last_rows(model, config, "model.layers.1")
    static = config.compilation_config.static_forward_context
    assert model.layers[0].last_rows is None
    if model.layers[1].last_rows is None:
        assert not static
        return None
    assert model.layers[1].last_rows == NAME and list(static) == [NAME]
    assert static[NAME].layer is model.layers[1] and static[NAME].max_seq_len == MAX_LEN
    return model


def test_the_last_layer_gets_the_op_only_with_the_switch(monkeypatch):
    assert _bound(monkeypatch=monkeypatch) is not None
    assert _bound(switch=False, monkeypatch=monkeypatch) is None


@pytest.mark.parametrize(
    "change",
    [
        # who reads the other rows
        {"speculative_config": object()},
        {"pipeline_parallel_size": 2},
        # other kinds of steps, other ranks
        {"tensor_parallel_size": 4},
        {"parallel_config": SimpleNamespace(data_parallel_size=2)},
        {"enable_dp_attention": True},
        {"enable_expert_parallel": True},
        {"eplb_enable": True},
        {"fake_eplb": True},
        {"prefill_context_parallel_size": 2},
        {"sequence_parallel_size": 2},
        {"decode_context_parallel_size": 2},
        {"index_cache_shards": 4},
        {"enable_tbo": True},
        {"enable_tbo_decode": True},
        {"enable_mixed_prefill_decode": True},
        {"enable_rapidserve": True},
        {"kv_cache_block_size": 256},
    ],
    ids=lambda change: next(iter(change)),
)
def test_a_deployment_that_reads_or_runs_more_keeps_every_row(monkeypatch, change):
    assert _bound(_config(**change), monkeypatch=monkeypatch) is None


@pytest.mark.parametrize(
    "layer",
    [
        {"is_moe_layer": False},
        {"tp1": True},
        {"launch_a_seam": "seam"},
        {"dense_seam": "seam"},
        {"prev_tp_small_block": (object(),)},
        {"attn": {"skip_index_topk": True}},
        {"attn": {"is_indexed_sparse_attention": False}},
        {"impl": {"kv_format": ""}},
        {"impl": {"index_cache_dtype": "fp8"}},
    ],
    ids=lambda layer: str(next(iter(layer.items()))),
)
def test_a_layer_on_another_path_keeps_every_row(monkeypatch, layer):
    assert _bound(layer=_decoder_layer(**layer), monkeypatch=monkeypatch) is None


@pytest.mark.parametrize(
    "where", ["gfx950", "plugin", "ATOM_FWD_DUMP_DIR", "ATOM_M3_DUMP_PREFILL_TOPK"]
)
def test_another_gpu_host_or_a_dump_keeps_every_row(monkeypatch, where):
    if where == "gfx950":
        monkeypatch.setattr(lr, "reads_page_table", lambda: False)
    elif where == "plugin":
        monkeypatch.setitem(
            sys.modules,
            "atom.plugin.prepare",
            SimpleNamespace(is_plugin_mode=lambda: True),
        )
    else:
        monkeypatch.setenv(where, "/some/dir")
    assert _bound(monkeypatch=monkeypatch) is None


@pytest.mark.parametrize(
    "reader", ["compute_every_row", "taps", "aux layers", "text-only wrapper"]
)
def test_a_later_reader_gets_every_row_back(monkeypatch, reader):
    """In a forward run or traced from then on the layer is the plain one; code compiled before keeps the op."""
    model = _bound(monkeypatch=monkeypatch)
    static = mm.get_current_atom_config().compilation_config.static_forward_context
    causal_lm = SimpleNamespace(model=model)
    if reader == "taps":
        mm.MiniMaxM3Model.set_aux_hidden_state_rows(model, (), ())
    elif reader == "aux layers":
        mm.MiniMaxM3SparseForCausalLM.set_aux_hidden_state_layers(causal_lm, (0,))
    elif reader == "text-only wrapper":
        wrapper = SimpleNamespace(language_model=causal_lm)
        mm.MiniMaxM3SparseForConditionalGenerationTextOnly.compute_every_row(wrapper)
    else:
        model.compute_every_row()
    assert model.layers[1].last_rows is None and static[NAME].every_row
    model.compute_every_row()  # and again: nothing left to do


def test_a_hidden_state_export_asks_for_every_row(monkeypatch):
    for name in (
        "torchspec.config.mooncake_config",
        "torchspec.transfer.mooncake.eagle_store",
    ):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    asked = []
    attrs = {"compute_every_row": lambda: asked.append(True)}
    runner = SimpleNamespace(
        label="r", _find_model_attr=attrs.get, _register_hidden_state_hooks=lambda: True
    )
    assert rollout.RLHFModelRunner.configure_hidden_states(runner, [3], {}) == [3]
    assert asked == [True]


# ------------------------------------------------------------------ the model's forward


@pytest.mark.parametrize("bound", [False, True])
def test_the_model_leaves_its_final_norm_to_the_op(monkeypatch, bound):
    norms = []
    layers = [MagicMock(return_value=("h0", "r0"), last_rows=None, embed_norm=False)]
    layers.append(
        MagicMock(return_value=("h1", "r1"), last_rows=NAME if bound else None)
    )
    rank = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    monkeypatch.setattr(mm, "get_pp_group", lambda: rank)
    model = SimpleNamespace(
        layers=layers,
        start_layer=0,
        end_layer=2,
        sp_ar=False,
        aux_hidden_state_layers=(),
        get_input_embeddings=lambda ids: "embedded",
        _final_norm=lambda x, res: norms.append((x, res)) or ("normed", "stream"),
    )
    got = mm.MiniMaxM3Model.forward(model, "ids", "positions")
    layers[1].assert_called_once_with("positions", "h0", "r0")
    assert (got, norms) == (("h1", []) if bound else ("normed", [("h1", "r1")]))


def test_the_layer_hands_the_op_its_qkv_input(monkeypatch):
    """The input norm stays in front of the op (it may run the previous MoE's gather-reduce); the attention, the
    MoE and the norm behind it do not run outside."""
    seen = []
    layer = _decoder_layer(last_rows=NAME)
    layer.input_ar_mxfp8, layer._ep_tail_norm, layer.fly_norm = True, False, True
    layer.self_attn.qkv_proj = None
    layer.input_layernorm = SimpleNamespace(weight="w", variance_epsilon=1e-6)
    monkeypatch.setattr(mm, "_fused_ar_rms_quant", lambda linear, on: mm._MXFP8_QUANT)
    ops = torch.ops.aiter
    monkeypatch.setattr(
        ops, "minimax_m3_norm_mxfp8", lambda *a: ("codes", "scales", "res")
    )
    monkeypatch.setattr(
        ops, "minimax_m3_last_layer", lambda *a: seen.append(a) or "normed"
    )
    assert layer.forward("positions", "h", "r") == ("normed", "res")
    assert seen == [("positions", "codes", "scales", "res", NAME)]
