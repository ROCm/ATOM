# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""ATOM_MINIMAX_M3_LAST_LAYER_LOGIT_ROWS on gfx1250, at one rank's heads (TP 1).

``SparseMHAPagedAttentionImpl.forward_rows`` (the rows the LM head reads, on the decode kernels) against
``forward_impl`` (every row, on the prefill's): the K / V and index pools hold the same bytes; each logit row, over the
same visible tokens, selects its best blocks by the exact products of its index query and keys, up to the rounding of
that query in the path's scorer (two E4M3 terms in a decode's, one in a prefill's: near the cut the two paths may
differ in a block); and where they select the same, its output is the same to rounding, as BF16 and as o_proj's MXFP8
input. Then the op itself in real graphs: a token graph recorded on a dummy step and replayed on live ones, and a
captured decode batch.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("runs gfx1250 kernels; needs a GPU", allow_module_level=True)

from aiter.jit.utils.chip_info import get_gfx_runtime

if get_gfx_runtime() != "gfx1250":
    pytest.skip("the logit-row prefill is gfx1250's", allow_module_level=True)

from atom.model_ops import attention_mha as mha
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.attentions.pool_layout.entry_arena import EntryField
from atom.model_ops.minimax_m3 import index_topk, last_rows, sparse_attn_nvfp4
from atom.model_ops.minimax_m3.index_fp4 import fp4_index_row_bytes
from atom.model_ops.minimax_m3.sparse_attn import make_sparse_prefill_metadata
from atom.models.minimax_m3 import model as mm
from atom.utils import forward_context as fc
from atom.utils import region_graph

pytestmark = pytest.mark.arch("gfx1250")

D, PAGE, EPS = 128, 128, 1e-6
NQ, NKV = 64, 4
WIDTH = (NQ + 3 * NKV + 1) * D
# (tokens cached by an earlier step, tokens of this one): a long prompt's tail, a few tokens behind a long prefix, a
# prompt of fewer blocks than a row selects, one that ends on a block's last token, a single token
REQUESTS = ((3000, 4000), (2100, 30), (0, 200), (384, 128), (5000, 1))
# the kernels a MiniMax-M3.1 prefill server runs with, beside the defaults
SERVED = {
    "ATOM_M3_PA_FUSED_REDUCE": "1",
    "ATOM_M3_SPARSE_PREFILL_REUSE_IMPL": "v3",
    "ATOM_M3_SPARSE_PREFILL_REUSE_TQ": "8",
    "ATOM_M3_SPARSE_PREFILL_REUSE_OPTS": "mxfp8=1",
    "ATOM_MINIMAX_M3_FLY_QK_NORM": "1",
    "ATOM_MINIMAX_M3_FLY_BLOCK_TOPK": "1",
}


@pytest.fixture(params=["defaults", "served"])
def flags(request, monkeypatch):
    cached = (
        sparse_attn_nvfp4._prefill_reuse_impl,
        index_topk._fly_block_topk,
        mha._fly_qk_norm_insert,
    )
    for name in SERVED:
        monkeypatch.delenv(name, raising=False)
    if request.param == "served":
        for name, value in SERVED.items():
            monkeypatch.setenv(name, value)
    for choice in cached:
        choice.cache_clear()
    yield request.param
    for choice in cached:
        choice.cache_clear()


class Rig:
    """The sparse attention impl over an NVFP4 K / V pool and an NVFP4 index of its own."""

    def __init__(self, pages, seed=0):
        g = torch.Generator(device="cuda").manual_seed(seed)

        def norm():
            weight = (torch.randn(D, generator=g, device="cuda") * 0.3).bfloat16()
            return SimpleNamespace(weight=weight, variance_epsilon=EPS)

        impl = self.impl = object.__new__(mha.SparseMHAPagedAttentionImpl)
        torch.nn.Module.__init__(impl)
        impl.num_heads, impl.num_kv_heads, impl.head_dim, impl.scale = (
            NQ,
            NKV,
            D,
            D**-0.5,
        )
        impl.num_idx_heads, impl.index_q_size, impl.index_head_dim = NKV, NKV * D, D
        impl.topk, impl.init_blocks, impl.local_blocks = 16, 0, 1
        impl.kv_cache_dtype, impl.index_cache_dtype = "fp8", "v4g_fp4"
        impl.kv_format, impl.kv_nvfp4, impl.layer_num = "nvfp4", True, 0
        impl._nvfp4_attention_checked = impl.skip_index_topk = False
        impl.indexer_cp_group = impl.index_topk_cache_state = impl.index_stage = None
        impl.fused_qkv_linear, impl.qkv_chain_codes = None, {}
        impl.q_norm, impl.k_norm, impl.index_q_norm, impl.index_k_norm = (
            norm() for _ in range(4)
        )
        impl.rotary_emb = SimpleNamespace(rotary_dim=64)
        impl._prefill_score_reserve = lambda: None
        self.pools, self.cache = self._pools(pages)
        self.selected = []

        def attention(impl, *args, **kwargs):
            self.selected.append((args[5].clone(), args[9][1].clone()))
            return type(impl)._nvfp4_attention(impl, *args, **kwargs)

        impl._nvfp4_attention = MethodType(attention, impl)

        def stash(impl, index_q, *args):
            self.queries = index_q  # of the rows whose blocks are selected next
            return type(impl)._stash_index_q(impl, index_q, *args)

        impl._stash_index_q = MethodType(stash, impl)

    def index_keys(self):
        """The cached index keys, ``[pages, PAGE, D]`` fp32: two e2m1 codes a byte, the even element's low, times an
        E4M3 scale per 16."""
        byte = self.impl.index_cache
        code = torch.stack([byte & 15, byte >> 4], dim=-1).flatten(-2)
        sizes = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device="cuda")
        size = sizes[(code & 7).long()]
        scale = self.impl.index_scale.view(torch.float8_e4m3fn).float()
        return torch.where(code > 7, -size, size) * scale.repeat_interleave(16, dim=-1)

    def _pools(self, pages):
        """The pool the attention builder allocates for one such layer, the index a field of it, and the views it binds;
        every byte of it."""
        payload, scale = fp4_index_row_bytes(D)
        pool = MhaKvPool(
            layers=1,
            block_size=PAGE,
            num_kv_heads=NKV,
            head_dim=D,
            kv_dtype=torch.float8_e4m3fn,
            kv_format="nvfp4",
            extra_fields=(
                EntryField("index", 1, (PAGE * payload,), torch.uint8),
                EntryField("index_scale", 1, (PAGE * scale,), torch.uint8),
            ),
        )
        pool.allocate(pages, torch.device("cuda"))
        planes = [plane for _, plane in pool.region_tensors()]
        for plane in planes:
            plane.fill_(0xEE)

        def index(name, width):
            return pool.field_view(name, 0, torch.uint8, (-1, PAGE, width))

        self.impl.index_cache = index("index", payload)
        self.impl.index_scale = index("index_scale", scale)
        k, v = pool.kv_views(0)
        k_scale, v_scale = pool.scale_views(0)
        cache = SimpleNamespace(k_cache=k, v_cache=v, k_scale=k_scale, v_scale=v_scale)
        return planes, {"layer_0": cache}


def make_step(monkeypatch, cache, requests, table, running_bs, pad=0):
    """The forward context of a prefill of ``requests``' (cached, new) tokens, laid out as the attention builder does:
    the per-request arrays padded to ``running_bs`` with empty requests, the rows to a token-graph bucket.
    """
    kw = {"dtype": torch.int32, "device": "cuda"}
    bs, empty = len(requests), [0] * (running_bs - len(requests))
    cached, new = zip(*requests)
    counts, before = torch.tensor([*new, *empty], **kw), torch.tensor(
        [*cached, *empty], **kw
    )
    rows = sum(new)
    of = torch.arange(running_bs, device="cuda").repeat_interleave(counts)
    cu = torch.zeros(running_bs + 1, **kw)
    cu[1:] = counts.cumsum(0)
    positions = torch.arange(rows, device="cuda") - cu[of] + before[of]
    slots = table[of, positions // PAGE].long() * PAGE + positions % PAGE
    md = fc.AttentionMetaData(
        cu_seqlens_q=cu,
        context_lens=before + counts,
        block_tables=table[:running_bs],
        slot_mapping=torch.nn.functional.pad(slots, (0, pad), value=-1),
    )
    md.sparse_attention_metadata = make_sparse_prefill_metadata(
        cu_seqlens_q=cu[: bs + 1],
        seq_lens=md.context_lens[:bs],
        block_table=table[:bs],
        slot_mapping=md.slot_mapping,
        max_query_len=max(new),
        max_seq_len=max(c + n for c, n in requests),
        num_prefills=bs,
        num_prefill_tokens=rows,
        num_idx_heads=NKV,
    )
    positions = torch.nn.functional.pad(positions, (0, pad))
    context = fc.Context(
        positions=positions,
        is_prefill=True,
        scheduled_bs=bs,
        running_bs=running_bs,
        scheduled_tokens=rows,
        running_tokens=rows + pad,
    )
    ctx = fc.ForwardContext(attn_metadata=md, kv_cache_data=cache, context=context)
    monkeypatch.setattr(fc, "_forward_context", ctx)
    return ctx, positions


def assert_best_blocks(keys, table, chosen, queries, tolerance):
    """Each request's logit row chose (``chosen``, [heads, requests, 16], -1 for none) its last block and the best of the
    others, scored by the largest product of its index query ([requests, heads, D]) with a key it sees; a block left out
    may beat one that was taken by ``tolerance`` of its score."""
    for row, (cached, new) in enumerate(REQUESTS):
        tokens = cached + new
        pages = table[row, : -(-tokens // PAGE)].long()
        product = queries[row].float() @ keys[pages].flatten(0, 1)[:tokens].T
        product = torch.nn.functional.pad(
            product, (0, -tokens % PAGE), value=-torch.inf
        )
        for score, ids in zip(
            product.unflatten(1, (-1, PAGE)).amax(-1), chosen[:, row]
        ):
            ids = ids[ids >= 0].long()
            assert len(ids.unique()) == len(ids) == min(16, len(pages))
            taken = torch.zeros_like(score, dtype=torch.bool)
            taken[ids] = True
            assert taken[-1]
            score[-1] = torch.inf
            if not taken.all():
                assert score[taken].min() >= score[~taken].max() * (1 - tolerance)


def values(codes, scales, rows):
    """What `rows` of o_proj's MXFP8 input stand for."""
    codes, scales = (
        t.view(torch.uint8)[rows].view(t.dtype).cpu().float() for t in (codes, scales)
    )
    return codes * scales.repeat_interleave(32, dim=1)


def split(qkv):
    """The QKV projection's q, k and v."""
    return qkv.split([NQ * D, NKV * D, NKV * D, NKV * D, D], dim=-1)[:3]


def rigs(monkeypatch, requests, running_bs, max_len):
    """Two rigs whose pools hold the cached tokens of ``requests`` (cached, new) from an earlier step; their block
    table, and a source of QKV rows."""
    g = torch.Generator(device="cuda").manual_seed(3)
    lengths = [cached + new for cached, new in requests]
    blocks = [-(-n // PAGE) for n in lengths]
    ids = torch.randperm(sum(blocks), generator=g, device="cuda").int().split(blocks)
    table = torch.zeros(running_bs, max_len // PAGE, dtype=torch.int32, device="cuda")
    for row, pages in zip(table, ids):
        row[: len(pages)] = pages
    freq = 5e6 ** (-torch.arange(0, 64, 2, device="cuda", dtype=torch.float64) / 64)
    angle = (
        torch.arange(max(lengths), device="cuda", dtype=torch.float64)[:, None] * freq
    )
    cos_sin = torch.cat([angle.cos(), angle.sin()], 1).bfloat16()
    monkeypatch.setattr(mm, "_minimax_m3_cos_sin_cache", lambda *a: cos_sin)

    def qkv(rows):
        x = torch.randn(rows, WIDTH, generator=g, device="cuda")
        x[
            :, (NQ + NKV) * D : (NQ + 2 * NKV) * D
        ] *= 16  # V: outputs far above the tolerance
        return x.bfloat16()

    every, last = Rig(sum(blocks)), Rig(sum(blocks))
    earlier = [(0, cached) for cached, _ in requests if cached]
    held = table[[i for i, (cached, _) in enumerate(requests) if cached]]
    x = qkv(sum(n for _, n in earlier))
    for rig in (every, last) if earlier else ():
        _, positions = make_step(monkeypatch, rig.cache, earlier, held, len(earlier))
        rig.impl.forward_impl(*split(x), position=positions, qkv=x.clone())
        rig.selected.clear()
    return every, last, table, qkv


def attend(rig, positions, x, mxfp8):
    """Every row through ``rig``: the BF16 output, or o_proj's MXFP8 input (codes, scales)."""
    out = {}
    if mxfp8:
        kw = {"device": "cuda"}
        out["quantized_output"] = torch.empty(
            len(x), NQ * D, dtype=torch.float8_e4m3fn, **kw
        )
        out["output_scale"] = torch.empty(
            len(x), NQ * 4, dtype=torch.float8_e8m0fnu, **kw
        )
    got = rig.impl.forward_impl(*split(x), position=positions, qkv=x.clone(), **out)
    return tuple(out.values()) or got


@pytest.mark.parametrize("max_len", [1 << 16, 1 << 20])
@pytest.mark.parametrize("running_bs, pad", [(5, 0), (8, 249)])
@torch.inference_mode()
def test_the_logit_rows_attend_as_among_every_row(
    monkeypatch, flags, running_bs, pad, max_len
):
    every, last, table, qkv = rigs(monkeypatch, REQUESTS, running_bs, max_len)
    x = qkv(sum(new for _, new in REQUESTS) + pad)
    for mxfp8 in (False, True):
        _, positions = make_step(
            monkeypatch, every.cache, REQUESTS, table, running_bs, pad
        )
        want = attend(every, positions, x, mxfp8)

        ctx, positions = make_step(
            monkeypatch, last.cache, REQUESTS, table, running_bs, pad
        )
        rows = last_rows.logit_rows(ctx, max_len, NKV)
        got = last.impl.forward_rows(
            *split(x), positions, x.clone(), None, rows, mxfp8_out=mxfp8
        )
        torch.cuda.synchronize()

        for a, b in zip(last.pools, every.pools):
            assert torch.equal(a, b)
        n, head = rows.count, rows.index[: rows.count]
        assert head.tolist() == [3999, 4029, 4229, 4357, 4358]
        (all_ids, all_lens), (some_ids, some_lens) = (
            every.selected.pop(),
            last.selected.pop(),
        )
        assert some_ids.shape == (NKV, running_bs, 16)
        assert torch.equal(some_lens.view(-1, NKV)[:n], all_lens.view(-1, NKV)[head])
        some_ids, all_ids = some_ids[:, :n], all_ids[:, head]
        queries = last.queries.view(-1, NKV, D)[:n]
        assert torch.equal(queries, every.queries.view(-1, NKV, D)[head])
        keys = last.index_keys()
        assert_best_blocks(keys, table, some_ids, queries, tolerance=0.01)
        assert_best_blocks(keys, table, all_ids, queries, tolerance=0.05)
        # (request, K / V head) pairs that attend to the same blocks
        same = (some_ids.sort().values == all_ids.sort().values).all(-1).T.cpu()
        assert same.float().mean() > 0.5
        if mxfp8:
            assert got[0].shape == (running_bs, NQ * D)
            a, b = values(*got, slice(n)), values(*want, head)
            close = {"atol": 5e-2, "rtol": 1e-1}
        else:
            assert want[head].isfinite().all() and want[head].abs().max() > 1
            a, b = got[:n].cpu(), want[head].cpu()
            close = {"atol": 3e-2, "rtol": 3e-2}
        a, b = (t.unflatten(1, (NKV, -1))[same] for t in (a, b))
        torch.testing.assert_close(a, b, **close)


# ------------------------------------------------------------------ the op in real graphs

HIDDEN, BUCKET, NAME = 256, 512, "last"


class _Attention:
    """An attention that hands its input on, so every row of the layer depends on that row alone."""

    num_idx_heads = NKV

    def __call__(self, positions, hidden_states, hidden_states_scale):
        return hidden_states

    def attend_rows(self, positions, hidden_states, hidden_states_scale, rows):
        return None if rows is None else hidden_states.index_select(0, rows.index)

    @staticmethod
    def project_output(attended):
        return attended


def _forward(positions, x):
    h = torch.ops.aiter.minimax_m3_last_layer(positions, x * 2, None, x + 1, NAME)
    return h * 3


def _expected(x):
    h, residual = x * 2, x + 1
    return ((h * 5 + residual) - residual * 0.5) * 3


@pytest.fixture
def toy(monkeypatch):
    layer = SimpleNamespace(
        self_attn=_Attention(),
        feed_forward=lambda h, residual: (h * 5 + residual, residual),
    )
    norm = lambda h, residual: (h - residual * 0.5, h + residual)
    last = last_rows.LastLayer(layer, norm, 1 << 16)
    static = SimpleNamespace(static_forward_context={NAME: last})
    config = SimpleNamespace(compilation_config=static)
    monkeypatch.setattr(last_rows, "get_current_atom_config", lambda: config)
    return last


@pytest.mark.parametrize("direct", ["0", "1"])
@torch.inference_mode()
def test_a_recorded_token_graph_replays_live_steps(monkeypatch, toy, direct):
    """Steps of one to four requests, one that ends no prompt between them, on a graph recorded on a dummy step."""
    monkeypatch.setenv("ATOM_TOKEN_GRAPH_DIRECT_OUTPUT", direct)
    table = torch.zeros(8, 512, dtype=torch.int32, device="cuda")
    x = torch.randn(BUCKET, HIDDEN, device="cuda").bfloat16()
    positions = torch.zeros(BUCKET, dtype=torch.int64, device="cuda")
    ctx, _ = make_step(monkeypatch, {}, [(0, BUCKET)], table, 1)
    ctx.context.is_dummy_run = True
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        _forward(positions, x)
        pool = torch.cuda.graph_pool_handle()
        segments, _ = region_graph._record_segments(_forward, positions, x, pool=pool)
    torch.cuda.current_stream().wait_stream(stream)

    for new, running_bs, finals in (
        ((300,), 1, 1),
        ((7, 1, 400), 4, 3),
        ((100, 412), 2, 0),
        ((1, 2, 3, 4), 8, 2),
    ):
        pad = BUCKET - sum(new)
        ctx, _ = make_step(
            monkeypatch, {}, [(0, n) for n in new], table, running_bs, pad
        )
        sync = SimpleNamespace(max_final_requests_across_dp=finals)
        ctx.context.forward_mode = SimpleNamespace(sync=sync)
        x.copy_(torch.randn_like(x))
        got = segments.replay().clone()
        if finals:
            head = torch.tensor(new, device="cuda").cumsum(0) - 1
            assert torch.equal(got[head], _expected(x)[head])


@torch.inference_mode()
def test_a_captured_decode_batch_runs_every_row(monkeypatch, toy):
    table = torch.zeros(8, 512, dtype=torch.int32, device="cuda")
    ctx, _ = make_step(monkeypatch, {}, [(0, 1)] * 8, table, 8)
    ctx.context.is_prefill = False
    x = torch.randn(8, HIDDEN, device="cuda").bfloat16()
    positions = torch.zeros(8, dtype=torch.int64, device="cuda")
    _forward(positions, x)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _forward(positions, x)
    x.copy_(torch.randn_like(x))
    graph.replay()
    assert torch.equal(out, _expected(x))
