# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The FP4 sparse indexer on the GPU stack: the component cross-check against
the bytes the production writer emits, the DCP prefill staging, and the
writer adapter. The predicate, the ABI shapes and the KV pool:
test_sparse_indexer_fp4.py.

`indexer_qk_rope_quant_and_cache` in FP4 mode is the only writer of the packed
E2M1 Q/K and their e8m0 planes, and `flydsl_pa_mqa_logits_fp4[_prefill]` the
only readers, so what is worth checking is that the two agree on a real DSA
indexer's shapes (H=32, D=128, kv_block=64, block_k=256) -- decode at a
speculation width and at the DCP path's one row per query token, prefill down
both schedule paths. The reference dequantizes
exactly what the writer produced, so a disagreement is a layout bug, not
rounding.
"""

from types import MethodType, SimpleNamespace

import numpy as np
import pytest
import torch
from sparse_indexer_fp4_helpers import expect_scale_row

from atom.model_ops.indexer.layout import fp4_scale_byte
from atom.model_ops.sparse_indexer_fp4 import (
    FP4_KV_BLOCK_SIZE,
    FP4_QUANT_BLOCK_SIZE,
    fp4_index_scale_rows,
    fp4_q_scale_shape,
)

HEADS, HEAD_DIM, _BLOCK = 32, 128, FP4_KV_BLOCK_SIZE
WEIGHTS_SCALE = HEAD_DIM**-0.5 * HEADS**-0.5
_E2M1_MAG = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
_E2M1 = torch.cat([_E2M1_MAG, -_E2M1_MAG])

# The FP4 paged-MQA-logits kernels are gfx950-only.
gfx950 = pytest.mark.arch("gfx950")


def test_index_cache_scale_exists_before_pool_allocation():
    from atom.models import deepseek_v2

    cache = deepseek_v2.DeepseekV32IndexerCache(
        head_dim=132, dtype=torch.uint8, prefix="indexer.k_cache", cache_config="fp8"
    )
    # Compilation sees a tensor before allocation rebinds the FP4 plane.
    assert isinstance(cache.kv_cache_scale, torch.Tensor)
    assert cache.kv_cache_scale.dtype == torch.uint8
    assert cache.kv_cache_scale.numel() == 0
    assert cache.kv_cache[0].numel() == 0
    allocated = torch.empty((2, 4, 64), dtype=torch.uint8)
    cache.kv_cache_scale = allocated
    assert cache.kv_cache_scale is allocated


@pytest.fixture
def single_dcp_rank(monkeypatch):
    """Run the cross-check single-rank."""
    # ATOM's shim reads the DCP world size off the global config, which a unit
    # test has no reason to build.
    from atom.model_ops import attention_mla

    monkeypatch.setattr(attention_mla, "get_dcp_world_size", lambda: 1)


def _dequant(packed: torch.Tensor, e8m0: torch.Tensor) -> torch.Tensor:
    """`[..., D // 2]` E2M1 pairs plus `[..., D // 32]` e8m0 -> fp32 `[..., D]`."""
    nibbles = torch.empty(
        *packed.shape[:-1], packed.shape[-1] * 2, dtype=torch.long, device=packed.device
    )
    nibbles[..., 0::2] = packed & 0xF
    nibbles[..., 1::2] = packed >> 4
    scale = torch.exp2(e8m0.float() - 127.0).repeat_interleave(
        FP4_QUANT_BLOCK_SIZE, dim=-1
    )
    return _E2M1.to(packed.device)[nibbles] * scale


def _paged_layout(batch: int, ctx_len: int):
    """A shuffled block table plus the slot of every KV token."""
    blocks_per_seq = ctx_len // _BLOCK
    num_blocks = batch * blocks_per_seq
    table = torch.randperm(num_blocks, device="cuda").to(torch.int32)
    table = table.reshape(batch, blocks_per_seq)
    token = torch.arange(ctx_len, device="cuda").repeat(batch)
    seq = torch.arange(batch, device="cuda").repeat_interleave(ctx_len)
    slots = table[seq, token // _BLOCK].long() * _BLOCK + token % _BLOCK
    return table, num_blocks, token, seq, slots


def _fused_fp4(slots, positions, num_blocks, weight_gain=1.0, weights_fill=0.0):
    """The production writer, in FP4 mode. Returns everything it emits.

    Through ATOM's own shim rather than `aiter.` directly: the shim is what
    decides `compute_all_q_rope` and forwards the two scale buffers, so it is
    the seam worth covering.
    """
    from atom.model_ops import attention_mla

    rows = slots.shape[0]
    u8 = {"dtype": torch.uint8, "device": "cuda"}
    bf16 = {"dtype": torch.bfloat16, "device": "cuda"}
    angles = torch.randn(4096, 32, device="cuda")
    norm = torch.randn(HEAD_DIM, dtype=torch.float32, device="cuda")
    weights = (torch.randn(rows, HEADS, device="cuda") * weight_gain).bfloat16()
    q_fp4 = torch.zeros(rows, HEADS, HEAD_DIM // 2, **u8)
    q_scale = torch.zeros(fp4_q_scale_shape(rows, HEADS, HEAD_DIM), **u8)
    weights_out = torch.full_like(weights, weights_fill)
    kv_cache = torch.zeros(num_blocks, 1, 4, _BLOCK, 16, **u8)
    kv_scale = torch.zeros(num_blocks, 1, 4, _BLOCK, **u8)
    attention_mla.indexer_qk_rope_quant_and_cache(
        torch.randn(rows, HEADS, HEAD_DIM, **bf16),
        q_fp4,
        weights,
        weights_out,
        torch.randn(rows, HEAD_DIM, **bf16),
        kv_cache,
        slots,
        norm,
        norm,
        positions,
        angles.cos().bfloat16(),
        angles.sin().bfloat16(),
        1e-6,
        FP4_QUANT_BLOCK_SIZE,
        "ue8m0",
        WEIGHTS_SCALE,
        is_neox=True,
        q_scale_out=q_scale,
        kv_cache_scale=kv_scale,
    )
    return q_fp4, q_scale, weights_out, kv_cache, kv_scale


@gfx950
@pytest.mark.parametrize("next_n", [5, 6])
def test_fp4_writer_covers_valid_rows_and_skips_padding(
    single_dcp_rank, monkeypatch, next_n
):
    from atom.model_ops import attention_mla

    batch, short = 2, 2
    rows = batch * next_n
    ends = torch.tensor(
        list(range(1, next_n + 1))
        + [max(0, short - next_n + row + 1) for row in range(next_n)],
        dtype=torch.int32,
        device="cuda",
    )
    valid = ends > 0
    slots = torch.full((rows,), -1, dtype=torch.int64, device="cuda")
    slots[:next_n] = torch.arange(next_n, device="cuda")
    slots[next_n:][valid[next_n:]] = 8 * _BLOCK + torch.arange(short, device="cuda")
    positions = (ends - 1).clamp_min(0).long()

    def write(fill):
        torch.manual_seed(7)
        return _fused_fp4(slots, positions, 16, weight_gain=0.1, weights_fill=fill)

    zero, poison = write(0.0), write(float("nan"))
    assert torch.equal(zero[2][valid], poison[2][valid])
    assert torch.isnan(poison[2][~valid]).all()
    assert torch.equal(zero[0][valid], poison[0][valid])
    assert torch.equal(zero[1][valid], poison[1][valid])
    assert torch.equal(zero[3], poison[3]) and torch.equal(zero[4], poison[4])

    # DCP computes every scheduled row instead of skipping slot<0 rows.
    monkeypatch.setattr(attention_mla, "get_dcp_world_size", lambda: 2)
    dcp_zero, dcp_poison = write(0.0), write(float("nan"))
    assert torch.equal(dcp_zero[2], dcp_poison[2])
    assert not torch.isnan(dcp_poison[2]).any()


def _written_cache_and_queries(batch, next_n, ctx_len, seed):
    """A paged cache plus `batch * next_n` query rows, both from the writer.

    The query rows get real slots of their own, which is what a decode step
    passes and what makes the writer compute Q at all.
    """
    torch.manual_seed(seed)
    rows = batch * next_n
    table, num_blocks, token, _, slots = _paged_layout(batch, ctx_len)
    *_, kv_cache, kv_scale = _fused_fp4(slots, token, num_blocks)
    q_fp4, q_scale, weights_out, *_ = _fused_fp4(
        torch.arange(rows, dtype=torch.int64, device="cuda"),
        torch.full((rows,), ctx_len - 1, dtype=torch.int64, device="cuda"),
        num_blocks,
        weight_gain=0.1,
    )
    return table, kv_cache, kv_scale, q_fp4, q_scale, weights_out, rows


def _oracle(q_fp4, q_scale, kv_cache, kv_scale, table, ctx_len, weights, rows_of):
    """The scorer's math in fp32 over the cache as written: per-head ReLU(q.k),
    weighted and summed. `rows_of` maps the per-sequence keys onto query rows."""
    batch = table.shape[0]
    token = torch.arange(ctx_len, device=kv_cache.device)
    phys = table[:, token // _BLOCK].long().unsqueeze(-1)
    pos = (token % _BLOCK).expand(batch, ctx_len).unsqueeze(-1)
    group = torch.arange(4, device=kv_cache.device)
    packed = kv_cache[phys, 0, group, pos].reshape(batch, ctx_len, HEAD_DIM // 2)
    keys = _dequant(packed, kv_scale[phys, 0, group, expect_scale_row(pos, _BLOCK)])
    # `[T, k_tiles, 4, 16, qs_pad]` -> the dense `[T, H, D // 32]` a reader sees.
    dense = (
        q_scale[..., : HEADS // 16]
        .permute(0, 4, 3, 1, 2)
        .reshape(q_scale.shape[0], HEADS, HEAD_DIM // FP4_QUANT_BLOCK_SIZE)
    )
    scores = torch.einsum(
        "rhd,rtd->rht", _dequant(q_fp4, dense.contiguous()), rows_of(keys)
    )
    return (torch.relu(scores) * weights.float().unsqueeze(-1)).sum(1) * WEIGHTS_SCALE


def _assert_agrees(got, want, visible, topk):
    """Cosine over the visible window and the worst row's top-k overlap: the two
    numbers that say whether the selection this feeds would differ."""
    mask = torch.arange(want.shape[1], device=want.device)[None, :] < visible[:, None]
    a, b = got[mask].double(), want[mask].double()
    cosine = (a @ b / (a.norm() * b.norm())).item()
    lens = [min(topk, int(n)) for n in visible]
    overlap = min(
        len(
            set(got[r, : int(visible[r])].topk(k).indices.tolist())
            & set(want[r, : int(visible[r])].topk(k).indices.tolist())
        )
        / k
        for r, k in enumerate(lens)
        if k
    )
    assert cosine > 0.9999, cosine
    assert overlap > 0.99, overlap


@gfx950
def test_decode_scores_the_cache_the_fused_writer_wrote(single_dcp_rank):
    """A speculation width's rows, a request's one sequence
    (`Fp4MqaRaggedMetadata`, as the decode scorer passes them): one row per
    (seq, step), each seeing one token less than the step after it. `next_n=1`
    is the DCP test's shape, so what this one holds down is a sequence's rows
    sharing its block table."""
    from aiter.ops.flydsl import flydsl_pa_mqa_logits_fp4

    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata

    batch, next_n, ctx_len = 2, 4, 768
    table, kv_cache, kv_scale, q_fp4, q_scale, weights_out, rows = (
        _written_cache_and_queries(batch, next_n, ctx_len, seed=0)
    )
    ctx_lens = torch.full((batch,), ctx_len, dtype=torch.int32, device="cuda")
    # Each of a request's next_n rows sees one token less than the one after it.
    row = torch.arange(rows, device="cuda")
    visible = (ctx_lens.repeat_interleave(next_n) - (next_n - 1 - row % next_n)).int()
    starts = torch.arange(0, (batch + 1) * next_n, next_n, device="cuda").int()
    logits = torch.empty(rows, ctx_len, dtype=torch.float32, device="cuda")
    flydsl_pa_mqa_logits_fp4(
        q_fp4.reshape(batch, next_n, HEADS, HEAD_DIM // 2),
        q_scale,
        kv_cache,
        kv_scale,
        weights=weights_out,
        max_seq_len=ctx_len,
        weight_scale=WEIGHTS_SCALE,
        kv_block_size=_BLOCK,
        out=logits,
        **Fp4MqaRaggedMetadata(starts, next_n, table).kernel_args(
            visible, heads=HEADS, page_size=_BLOCK, max_seq_len=ctx_len
        ),
    )

    want = _oracle(
        q_fp4,
        q_scale,
        kv_cache,
        kv_scale,
        table,
        ctx_len,
        weights_out,
        lambda keys: keys.repeat_interleave(next_n, dim=0),
    )
    _assert_agrees(logits, want, visible, topk=512)


def _fp4_query(q_fp4, q_scale):
    """The shared scorer's FP4 query: values and scales a row each, `[rows,
    1, ...]`, as `quantize_query` returns them."""
    return q_fp4.unsqueeze(1), q_scale.unsqueeze(1)


@gfx950
def test_v4_decode_scorer_takes_ragged_requests_and_padding(single_dcp_rank):
    """The shared scorer at a ragged MTP step, on rows as the V4 builder
    publishes them (`fp4_rows`, a request's rows together): requests of 4, 1
    and 3 rows (each row of a c-row request one token behind the next), an
    empty padding request and two padding rows. Every real row picks the
    cache's top-k within its own bound; a padding row picks nothing."""
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
    from atom.model_ops.indexer import IndexCache, fp4_rows, score_topk

    batch, next_n, ctx_len, topk = 3, 4, 768, 512
    table, kv_cache, kv_scale, q_fp4, q_scale, weights, _ = _written_cache_and_queries(
        batch, next_n, ctx_len, seed=1
    )
    counts = [4, 1, 3]
    seq = [b for b, c in enumerate(counts) for _ in range(c)]
    ends = [ctx_len - c + n + 1 for c in counts for n in range(c)]
    picks = [b * next_n + n for b, c in enumerate(counts) for n in range(c)]
    pad = 2
    rows = torch.tensor(picks + picks[:pad], device="cuda")
    starts = [0, *np.cumsum(counts).tolist(), sum(counts)]
    index_rows = fp4_rows(
        torch.tensor(ends + [0] * pad, dtype=torch.int32, device="cuda"),
        ctx_len,
        None,
        # The padding request's row too.
        Fp4MqaRaggedMetadata(
            torch.tensor(starts, dtype=torch.int32, device="cuda"),
            next_n,
            torch.cat([table, table[:1]]),
        ),
        heads=weights.shape[1],
        page_size=_BLOCK,
    )
    got = score_topk(
        _fp4_query(q_fp4[rows], q_scale[rows]),
        weights[rows].bfloat16(),
        IndexCache(kv_cache, kv_scale, _BLOCK),
        index_rows,
        topk=topk,
        weight_scale=WEIGHTS_SCALE,
    )

    want = _oracle(
        q_fp4[rows[: len(picks)]], q_scale[rows[: len(picks)]], kv_cache, kv_scale,
        table, ctx_len, weights[rows[: len(picks)]], lambda keys: keys[seq],
    )  # fmt: skip
    for r, end in enumerate(ends):
        chosen = set(got[r][got[r] >= 0].tolist())
        assert len(chosen) == min(topk, end) and max(chosen) < end, r
        best = set(want[r, :end].topk(min(topk, end)).indices.tolist())
        assert len(chosen & best) / len(best) > 0.99, r
    assert (got[len(picks) :] == -1).all()


@gfx950
def test_v4_prefill_scorer_on_an_idle_dp_rank(single_dcp_rank):
    """An idle DP rank's prefill, as the V4 builder publishes it at the running
    width: no scheduled request, one zero-length padding request on a padded
    block-table row, one padding row. The row picks nothing."""
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
    from atom.model_ops.indexer import IndexCache, fp4_rows, score_topk

    table, kv_cache, kv_scale, q_fp4, q_scale, weights, _ = _written_cache_and_queries(
        1, 1, 768, seed=1
    )
    index_rows = fp4_rows(
        torch.zeros(1, dtype=torch.int32, device="cuda"),
        1,
        None,
        Fp4MqaRaggedMetadata(
            torch.zeros(2, dtype=torch.int32, device="cuda"),
            0,
            torch.zeros_like(table[:1]),
        ),
        heads=weights.shape[1],
        page_size=_BLOCK,
    )
    got = score_topk(
        _fp4_query(q_fp4[:1], q_scale[:1]),
        weights[:1].bfloat16(),
        IndexCache(kv_cache, kv_scale, _BLOCK),
        index_rows,
        topk=512,
        weight_scale=WEIGHTS_SCALE,
    )
    assert (got == -1).all()


@gfx950
def test_dcp_decode_scores_each_query_token_over_its_own_local_window(
    single_dcp_rank,
):
    """The geometry `dcp_decode_candidate_exchange_fused` hands the scorer: one
    row per query token over this rank's shard, each its own sequence, so the
    windows are ragged whatever the speculation width."""
    from aiter.ops.flydsl import flydsl_pa_mqa_logits_fp4

    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata

    batch, next_n, width = 3, 4, 1024
    table, kv_cache, kv_scale, q_fp4, q_scale, weights_out, rows = (
        _written_cache_and_queries(batch, next_n, width, seed=2)
    )

    # Ragged on purpose: a draft position's extra token lands on ONE rank, so
    # the local lengths of a request's next_n rows do not all advance together.
    local_ctx = torch.tensor(
        [width - (r % 7) * 37 for r in range(rows)], dtype=torch.int32, device="cuda"
    )

    logits = torch.empty(rows, width, dtype=torch.float32, device="cuda")
    flydsl_pa_mqa_logits_fp4(
        q_fp4.reshape(rows, 1, HEADS, HEAD_DIM // 2),
        q_scale.reshape(rows, 1, *q_scale.shape[1:]),
        kv_cache,
        kv_scale,
        weights=weights_out,
        max_seq_len=width,
        weight_scale=WEIGHTS_SCALE,
        kv_block_size=_BLOCK,
        out=logits,
        **Fp4MqaRaggedMetadata(
            torch.arange(rows + 1, dtype=torch.int32, device="cuda"),
            1,
            table.repeat_interleave(next_n, dim=0),
        ).kernel_args(local_ctx, heads=HEADS, page_size=_BLOCK, max_seq_len=width),
    )

    want = _oracle(
        q_fp4,
        q_scale,
        kv_cache,
        kv_scale,
        table,
        width,
        weights_out,
        lambda keys: keys.repeat_interleave(next_n, dim=0),
    )
    _assert_agrees(logits, want, local_ctx, topk=512)


def test_dcp_prefill_staging_keeps_every_key_with_its_own_exponent(monkeypatch):
    """Staging moves two planes whose row axes disagree -- the packed one flat,
    the e8m0 one transposed -- so it cannot address them with a single index.

    Every index stays in bounds either way, so the failure is silent: keys come
    back wearing another row's exponent. Real exponents are nearly uniform
    inside a block because `k_norm` precedes the quantizer, which is why an
    end-to-end accuracy run can pass with this broken; the random planes here
    remove that cover.
    """
    from atom.model_ops.indexer import indexer_forward

    torch.manual_seed(0)
    block, world, src_pages = _BLOCK, 2, 4
    local = 64
    total_kv = world * local
    shape = {"dtype": torch.uint8, "device": "cpu"}
    data_src = torch.randint(0, 256, (src_pages, 1, 4, block, 16), **shape)
    scale_src = torch.randint(0, 256, (src_pages, 1, 4, block), **shape)

    # No source row may land on its own row, or a missing swizzle goes unseen.
    # Built by rotation, not randperm, so it holds on any box and RNG stream.
    g = torch.Generator().manual_seed(0)
    src_row = (torch.arange(local) + 1) % block
    src_page = torch.randperm(src_pages, generator=g).repeat(-(-local // src_pages))[
        :local
    ]
    slots = (src_page * block + src_row).to(torch.int32)

    tok = torch.arange(total_kv)
    gather_index = ((tok + 1) % local + local * (tok // local)).to(torch.int32)

    _src = slots[gather_index.long() % local].long()
    assert not torch.any(_src % block == tok % block), (
        "some source row lands on its own row; those positions cannot tell a "
        "correct swizzle from a missing one"
    )
    monkeypatch.setattr(
        indexer_forward,
        "get_dcp_group",
        lambda: SimpleNamespace(
            all_gather=lambda t, dim: t.repeat(world, *([1] * (t.dim() - 1)))
        ),
    )

    staged, staged_scale = indexer_forward._dcp_stage_indexer_fp4_prefill(
        data_src,
        scale_src,
        SimpleNamespace(
            dcp_indexer_gather_index=gather_index,
            # What the builder publishes, written out: one request, staged
            # from page 0.
            dcp_indexer_fp4_read_page=slots.long() // block,
            dcp_indexer_fp4_read_row=slots.long() % block,
            dcp_indexer_fp4_read_scale_row=expect_scale_row(
                slots.long() % block, block
            ),
            dcp_indexer_fp4_stage_page=tok // block,
            dcp_indexer_fp4_stage_row=tok % block,
            dcp_indexer_fp4_stage_scale_row=expect_scale_row(tok % block, block),
            dcp_indexer_fp4_stage_pages=-(-total_kv // block),
        ),
    )

    src = slots[gather_index.long() % local].long()
    got_rows = torch.arange(total_kv)
    q_dst = expect_scale_row(got_rows % block, block)
    q_src = expect_scale_row(src % block, block)
    assert torch.equal(
        staged[got_rows // block, 0, :, got_rows % block, :],
        data_src[src // block, 0, :, src % block, :],
    )
    assert torch.equal(
        staged_scale[got_rows // block, 0, :, q_dst],
        scale_src[src // block, 0, :, q_src],
    )


@pytest.mark.parametrize(
    "n_slots, n_iota",
    [(0, 0), (1, 1), (7, 5), (300, 100), (1023, 1024), (1025, 4000), (60_000, 232_003)],
)
def test_decompose_slots_matches_torch(n_slots, n_iota):
    """decompose_slots_triton vs torch: tile tails, either input longer, negative slots."""
    from atom.utils import block_convert

    g = torch.Generator().manual_seed(0)
    slots = torch.randint(-5 * _BLOCK, 40_000 * _BLOCK, (n_slots,), generator=g)
    slots = slots.to(torch.int32).cuda()
    lut = fp4_index_scale_rows(torch.arange(_BLOCK, dtype=torch.int32), _BLOCK).cuda()
    got = block_convert.decompose_slots_triton(slots, n_iota, _BLOCK, lut)

    token = torch.arange(n_iota, dtype=torch.int32, device="cuda")
    want = []
    for src in (slots, token):
        page, row = src // _BLOCK, src % _BLOCK
        want += [page, row, fp4_index_scale_rows(row, _BLOCK)]
    for i, (a, b) in enumerate(zip(got, want)):
        assert a.dtype == torch.int32 and torch.equal(a, b), i


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_builder_publishes_the_staging_indices_it_derives(device):
    """The builder's six staging index tensors, on the kernel and torch paths,
    and the staged pages' tables.

    Non-trivial block tables and mid-block sequence ends, so page, row and
    swizzled row all differ; on GPU this also pins outputs to their names.
    Each request's keys are staged from a page of their own, so its row of
    the staged tables pages them as its own block table does its cache --
    the scorer's columns are the request's own -- at the block tables' width,
    the tail zero rather than aliasing a real page.
    """
    # The MLA builder imports triton at module scope.
    from atom.model_ops.attentions import aiter_mla

    cls = aiter_mla.AiterMLAMetadataBuilder
    build = cls._build_dcp_indexer_fp4_prefill_meta
    block, bs, per_seq = 64, 2, 6
    # One-row staging buffers, so the step regrows them.
    var = {
        "dcp_indexer_fp4_slots": aiter_mla.CpuGpuBuffer(
            1, dtype=torch.int32, device=torch.device(device)
        ),
        "dcp_indexer_fp4_block_tables": aiter_mla.CpuGpuBuffer(
            1, per_seq, dtype=torch.int32, device=torch.device(device)
        ),
    }
    builder = SimpleNamespace(
        model_runner=SimpleNamespace(block_size=block, forward_vars=var),
        device=torch.device(device),
        max_bs=4,
        block_table_cols=per_seq,
    )
    builder._dcp_prefill_staging = MethodType(cls._dcp_prefill_staging, builder)
    if device == "cuda":
        rows = torch.arange(block, dtype=torch.int32, device=device)
        builder._fp4_scale_row_lut = fp4_index_scale_rows(rows, block)
    lpad = np.array([block + 5, 2 * block + 3], dtype=np.int64)
    cu_pad = np.concatenate([[0], np.cumsum(lpad)]).astype(np.int64)
    g_lens = np.array([100, 150], dtype=np.int64)
    g_cu = np.concatenate([[0], np.cumsum(g_lens)]).astype(np.int64)
    table = np.array([[7, 3, 0, 0], [11, 2, 9, 0]], dtype=np.int32)
    meta = SimpleNamespace()
    build(builder, meta, bs, "", lpad, cu_pad, g_cu, g_lens, table, layout="preshuffle")
    assert var["dcp_indexer_fp4_slots"].cpu.shape[0] == 450  # 200 read + 250 stage
    assert tuple(var["dcp_indexer_fp4_block_tables"].cpu.shape) == (2, per_seq)

    read = torch.tensor(
        [7 * block + j for j in range(block)]
        + [3 * block + j for j in range(5)]
        + [11 * block + j for j in range(block)]
        + [2 * block + j for j in range(block)]
        + [9 * block + j for j in range(3)]
    )
    # Request 0 over pages 0..1, request 1 from page 2.
    stage = torch.cat([torch.arange(100), 2 * block + torch.arange(150)])
    for side, src in (("read", read), ("stage", stage)):
        page = getattr(meta, f"dcp_indexer_fp4_{side}_page").cpu()
        row = getattr(meta, f"dcp_indexer_fp4_{side}_row").cpu()
        scale_row = getattr(meta, f"dcp_indexer_fp4_{side}_scale_row").cpu()
        assert page.dtype == row.dtype == scale_row.dtype == torch.int32, side
        assert torch.equal(page.long(), src // block), side
        assert torch.equal(row.long(), src % block), side
        assert torch.equal(scale_row.long(), expect_scale_row(src % block, block)), side
    assert meta.dcp_indexer_fp4_stage_pages == 5
    tables = meta.dcp_indexer_fp4_block_tables.cpu()
    assert tables.tolist() == [[0, 1, 0, 0, 0, 0], [2, 3, 4, 0, 0, 0]]


@gfx950
def test_dcp_prefill_stages_each_micro_batch_from_its_own_buffers(monkeypatch):
    """The real builder under DCP with TBO: its constructor sizes the DCP
    prefill's staging buffers, the step's and each micro-batch's ``ub{i}_``
    copy, and two prefills through `prepare_prefill` fill them in place --
    every set's gather index, staging slots and staged block tables out of
    that set's own buffer, none regrown, none bound to a publication group."""
    from atom.distributed.dcp_layout import dcp_padded_local_lens
    from atom.model_ops.attentions import aiter_mla
    from atom.model_ops.indexer.workspace import dcp_gather_index
    from atom.utils.tbo import cut_prefill_ubatches
    from gpu.test_h2d_attention_publication import (
        decode_batch,
        finish,
        make_runner,
        publish_query_prefix,
    )

    monkeypatch.setenv("ATOM_DCP_SPARSE_PREFILL", "q")
    monkeypatch.setattr(aiter_mla, "get_mla_metadata_v1", lambda *a, **kw: None)
    world = 2
    runner, builder = make_runner(
        monkeypatch, "mla", dcp=world, sparse=True, fp4=True, tbo=True
    )
    var = runner.forward_vars
    block, cols = runner.block_size, builder.block_table_cols
    interleave = builder.cp_kv_cache_interleave_size
    # One request's keys at the model length, its shard's read slots on top,
    # and a staged table row for each request the step can run.
    num_keys = runner.config.max_model_len
    shapes = {
        "dcp_gather_index": (num_keys,),
        "dcp_indexer_fp4_slots": (
            num_keys + dcp_padded_local_lens(num_keys, world, interleave),
        ),
        "dcp_indexer_fp4_block_tables": (runner.max_bs, cols),
    }
    prefixes = ("", "ub0_", "ub1_")
    homes = {p + name: var[p + name] for p in prefixes for name in shapes}
    for p in prefixes:
        for name, shape in shapes.items():
            buf = homes[p + name]
            assert tuple(buf.cpu.shape) == shape, p + name
            assert buf._publication is None, p + name
    assert len({id(buf) for buf in homes.values()}) == len(homes)

    for counts in ([20, 12], [9, 30, 17]):
        counts = np.asarray(counts, dtype=np.int32)
        bs, tokens = len(counts), int(counts.sum())
        batch = decode_batch(bs)
        batch.total_seqs_num_decode = batch.total_tokens_num_decode = 0
        batch.total_seqs_num_prefill = bs
        batch.total_tokens_num_prefill = batch.total_tokens_num = tokens
        batch.num_scheduled_tokens = counts
        batch.context_lens = counts.copy()
        batch.num_cached_tokens = [0] * bs
        batch.last_block_num_tokens = ((counts - 1) % 16 + 1).tolist()
        runner._advance_forward_vars()
        runner._gate_staging_reuse()
        publish_query_prefix(builder, batch, bs, tokens)
        slices = cut_prefill_ubatches(bs, counts, tokens)
        md, _ = builder.prepare_prefill(batch, bs, tokens, ubatch_slices=slices)
        finish(runner)
        torch.cuda.synchronize()
        sets = [("", md, bs)] + [
            (f"ub{i}_", ub_md, ub.request_slice.stop - ub.request_slice.start)
            for i, (ub, ub_md) in enumerate(zip(slices, md.ubatches, strict=True))
        ]
        for p, meta, n in sets:
            # The set's committed keys, as its own host mirrors hold them: a
            # micro-batch resuming a cut request has a cached prefix.
            committed = "cu_seqlens_k" if meta.has_cached else "cu_seqlens_q"
            g_cu = var[p + committed].np[: n + 1].astype(np.int64)
            g_lens = np.diff(g_cu)
            lpad = dcp_padded_local_lens(g_lens, world, interleave)
            cu_pad = np.r_[0, lpad.cumsum()]
            gather = dcp_gather_index([(0, n)], g_cu, cu_pad, world, interleave)[0]
            index = meta.dcp_indexer_gather_index
            assert index.data_ptr() == homes[p + "dcp_gather_index"].gpu.data_ptr()
            assert index.cpu().tolist() == gather.gather_index.tolist(), p
            # Each request's keys staged from a page of its own.
            pages = -(-g_lens // block)
            first = np.r_[0, pages.cumsum()]
            stage = np.repeat(first[:-1] * block - g_cu[:-1], g_lens) + np.arange(
                g_cu[-1]
            )
            slots = homes[p + "dcp_indexer_fp4_slots"].gpu
            n_read = int(cu_pad[-1])
            assert (
                slots[n_read : n_read + len(stage)].cpu().tolist() == stage.tolist()
            ), p
            staged = (
                meta.dcp_indexer_fp4_stage_page.long() * block
                + meta.dcp_indexer_fp4_stage_row.long()
            )
            assert staged.cpu().tolist() == stage.tolist(), p
            # The staged block tables, at the block tables' width.
            tables = meta.dcp_indexer_fp4_block_tables
            home = homes[p + "dcp_indexer_fp4_block_tables"]
            assert tables.data_ptr() == home.gpu.data_ptr(), p
            assert tables.cpu().tolist() == [
                [int(first[r]) + c if c < pages[r] else 0 for c in range(cols)]
                for r in range(n)
            ], p
        for name, buf in homes.items():
            assert var[name] is buf, name


def _assert_picks(got, want, ends, topk):
    """Each row's selection: as many keys as it may keep, none past its
    bound, and the oracle's top-k but for near-ties."""
    for r, end in enumerate(ends.tolist()):
        k = min(topk, end)
        chosen = set(got[r][got[r] >= 0].tolist())
        assert len(chosen) == k and (not chosen or max(chosen) < end), r
        if k:
            best = set(want[r, :end].topk(k).indices.tolist())
            assert len(chosen & best) / k > 0.99, r


def _prefill_rows(batch, ctx_len, bands=None, stripe=None, new_rows=None):
    """A ragged FP4 prefill over the writer's cache: one row per query token,
    each seeing `[0, its own position]` of its own sequence, a sequence's
    rows together -- the rows the MLA builder publishes. `new_rows`: each
    sequence's last that many tokens are its rows, the rest keys already
    cached (a prefix hit); all of them by default. `stripe`: `(rank,
    world)`, that rank's rows of a striped TP split as the V4 builder cuts
    them, a sequence's from the sequence's own start."""
    from atom.distributed.pcp_utils import pcp_owned_rows_by_request
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
    from atom.model_ops.indexer import IndexCache, RowSplit, fp4_rows

    torch.manual_seed(1)
    table, num_blocks, token, seq, slots = _paged_layout(batch, ctx_len)
    q_fp4, q_scale, weights, kv_cache, kv_scale = _fused_fp4(
        slots, token, num_blocks, weight_gain=0.1
    )
    counts = [ctx_len] * batch if new_rows is None else list(new_rows)
    if new_rows is not None:
        picked = torch.cat(
            [
                torch.arange((s + 1) * ctx_len - n, (s + 1) * ctx_len, device="cuda")
                for s, n in enumerate(counts)
            ]
        )
        q_fp4, q_scale, weights = q_fp4[picked], q_scale[picked], weights[picked]
        token, seq = token[picked], seq[picked]
    ends = (token + 1).to(torch.int32)
    starts = torch.from_numpy(np.cumsum([0, *counts])).cuda()
    max_qlen, split = max(counts), None
    if stripe is not None:
        rank, world = stripe
        split = RowSplit.striped(ends.shape[0], rank, world, group="tp")
        ends = ends[rank::world].contiguous()
        owned = pcp_owned_rows_by_request(starts.cpu().numpy(), rank, world, split.end)
        # As the builder groups them (`_stage_split_query_starts`), an empty rank too.
        starts = torch.from_numpy(owned).cuda()
        max_qlen = max(int(np.diff(owned).max()), 1)
    rows = fp4_rows(
        ends,
        ctx_len,
        None,
        Fp4MqaRaggedMetadata(starts.to(torch.int32), max_qlen, table),
        heads=HEADS,
        page_size=_BLOCK,
        bands=bands,
        split=split,
    )
    want = _oracle(
        q_fp4, q_scale, kv_cache, kv_scale, table, ctx_len, weights,
        lambda keys: keys[seq],
    )  # fmt: skip
    return (
        _fp4_query(q_fp4, q_scale),
        weights,
        IndexCache(kv_cache, kv_scale, _BLOCK),
        rows,
        ends,
        want,
    )


@gfx950
def test_prefill_scores_the_same_cache_seq_locally(single_dcp_rank):
    """A prefill scored ragged off the paged cache selects each row's top-k
    in its own sequence's columns."""
    from atom.model_ops.indexer import score_topk

    query, weights, cache, rows, ends, want = _prefill_rows(2, 512)
    got = score_topk(query, weights, cache, rows, topk=256, weight_scale=WEIGHTS_SCALE)
    _assert_picks(got, want, ends, topk=256)


@gfx950
@pytest.mark.parametrize("first", [256, 512, 768])
def test_prefill_band_selects_as_the_whole_batch(single_dcp_rank, first):
    """A band of rows -- a DCP rank's share, a sequence cut through -- selects
    exactly as those rows do in the whole batch: its launch counts sequences
    from its own first row, so a band planned wrong scores rows against
    another row's window. Same kernel on the same bytes, so any difference is
    an offset bug, not arithmetic."""
    from atom.model_ops.indexer import score_topk

    stride = 256
    query, weights, cache, whole, _, _ = _prefill_rows(2, 512)
    *_, band, _, _ = _prefill_rows(2, 512, bands=((first, first + stride),))
    kwargs = {"topk": 256, "weight_scale": WEIGHTS_SCALE, "stable": True}
    full = score_topk(query, weights, cache, whole, **kwargs)
    part = score_topk(query, weights, cache, band, **kwargs)
    span = slice(first, first + stride)
    assert torch.equal(part[span], full[span])


@gfx950
@pytest.mark.parametrize("world", [2, 4, 8])
@pytest.mark.parametrize(
    "new_rows",
    [None, (13, 1, 29), (1, 2)],
    ids=["whole_sequences", "prefix_hits", "one_row_ranks"],
)
def test_prefill_striped_rows_select_as_the_whole_batch(
    single_dcp_rank, monkeypatch, new_rows, world
):
    """A rank's rows of a striped TP split -- every `world`-th row, planned a
    sequence's together from its own counts -- select exactly as those rows
    do in the whole batch, in the rank's own slot: a row grouped
    under the wrong sequence scores another request's keys. Ragged prefix
    hits leave a rank one row of a sequence, or none; three rows in all
    leave a rank a single row, or no rows. One GPU holds one rank's slot, so
    the gather is left out."""
    from atom.model_ops.indexer import score as score_module
    from atom.model_ops.indexer import score_topk

    monkeypatch.setattr(score_module, "_gather_split", lambda out, split: None)
    batch = 2 if new_rows is None else len(new_rows)
    query, weights, cache, whole, ends, want = _prefill_rows(
        batch, 512, new_rows=new_rows
    )
    kwargs = {"topk": 256, "weight_scale": WEIGHTS_SCALE, "stable": True}
    full = score_topk(query, weights, cache, whole, **kwargs)
    _assert_picks(full, want, ends, topk=256)
    tokens = full.shape[0]
    for rank in range(world):
        *_, rows, _, _ = _prefill_rows(
            batch, 512, stripe=(rank, world), new_rows=new_rows
        )
        got = score_topk(query, weights, cache, rows, **kwargs)
        split = rows.split
        mine = got[split.slot : split.slot + split.end]
        assert torch.equal(mine, full[rank:tokens:world]), rank


def _fp4_decode_scorer(monkeypatch, rows, width, seed, max_bs=None):
    """The gfx950 decode scorer over `rows` query rows, each its own KV
    sequence, on step rows (`IndexRows`) the test republishes over
    fixed-address buffers, as the V4 builder does. Batch buffers hold
    `max_bs` sequences, block-table rows past the real ones zero (as
    `prepare_decode` publishes them out to `running_bs`)."""
    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata
    from atom.model_ops.indexer import IndexCache, fp4_rows, score_topk
    from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace
    from atom.utils import forward_context

    table, kv, ks, q, qs, weights, _ = _written_cache_and_queries(
        rows, 1, width, seed=seed
    )
    weights = weights.bfloat16()
    query = _fp4_query(q, qs)
    cache = IndexCache(kv, ks, _BLOCK)
    workspace = LogitsWorkspace.for_rows(rows, width, "cuda")
    max_bs = max(rows, max_bs or 0)
    padded_table = torch.zeros(
        max_bs, table.shape[1], dtype=table.dtype, device=table.device
    )
    padded_table[:rows] = table
    cu_buf = torch.zeros(max_bs + 1, dtype=torch.int32, device="cuda")
    ends = torch.zeros(rows, dtype=torch.int32, device="cuda")
    metadata = SimpleNamespace(index_rows=None)

    class StepContext:
        """The step a region reads at call time: its rows as last published,
        on the stream the caller issues on, outside the capture loop."""

        in_hipgraph = False

        @property
        def attn_metadata(self):
            return metadata

        @property
        def main_stream(self):
            return torch.cuda.current_stream()

    monkeypatch.setattr(forward_context, "get_forward_context", StepContext)

    def publish(counts, running_bs, max_q):
        """`counts` real sequences padded with empty ones to `running_bs`, as
        `prepare_query_metadata` stages them; per-row bounds zero on the pad
        rows. A new metadata object each step, as the builder makes one."""
        nonlocal metadata
        cu = np.full(running_bs + 1, sum(counts), dtype=np.int32)
        cu[0] = 0
        cu[1 : len(counts) + 1] = np.cumsum(counts)
        cu_buf[: running_bs + 1].copy_(torch.from_numpy(cu))
        bounds = [width - c + i + 1 for c in counts for i in range(c)]
        bounds += [0] * (rows - len(bounds))
        ends.copy_(torch.tensor(bounds, dtype=torch.int32))
        metadata = SimpleNamespace(
            index_rows=fp4_rows(
                ends,
                width,
                workspace,
                Fp4MqaRaggedMetadata(
                    cu_buf[: running_bs + 1], max_q, padded_table[:running_bs]
                ),
                heads=weights.shape[1],
                page_size=_BLOCK,
            )
        )
        return bounds

    def run():
        return score_topk(
            query,
            weights,
            cache,
            metadata.index_rows,
            topk=512,
            weight_scale=WEIGHTS_SCALE,
        )

    def check(got, counts, bounds):
        n_real = sum(counts)
        seq = [b for b, count in enumerate(counts) for _ in range(count)]
        if n_real:
            want = _oracle(
                q[:n_real],
                qs[:n_real],
                kv,
                ks,
                table[: len(counts)],
                width,
                weights[:n_real],
                lambda keys, seq=seq: keys[seq],
            )
            for row, end in enumerate(bounds[:n_real]):
                chosen = set(got[row][got[row] >= 0].tolist())
                best = set(want[row, :end].topk(512).indices.tolist())
                assert len(chosen) == 512 and max(chosen) < end
                assert len(chosen & best) / 512 > 0.99
        assert bool((got[n_real:] == -1).all())

    return publish, run, check


@gfx950
@pytest.mark.parametrize("running_bs,max_q", [(8, 1), (16, 4), (8, 8)])
def test_v4_fp4_decode_graph_replays_every_layout_of_its_batch(
    single_dcp_rank, monkeypatch, running_bs, max_q
):
    """The mqa_rowgroup launch is planned from the sequence count and the query
    span, so a captured scorer is valid for every step sharing both -- the key
    a request bucket (`ReqGraph`) uses: rectangular, ragged, DP/CG-padded with
    empty sequences, and all-empty."""
    from atom.model_ops.indexer import score as shared

    rows, width = running_bs * max_q, 768
    publish, run, check = _fp4_decode_scorer(monkeypatch, rows, width, seed=17)
    ragged = [max_q, 1] * (running_bs // 2)
    shapes = [
        [max_q] * running_bs,
        [max(1, max_q - i % max_q) for i in range(running_bs)],
        ragged,
        [max_q] * (running_bs // 2),
        [1],
        [],
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        publish(shapes[0], running_bs, max_q)
        for _ in range(3):
            run()
        stream.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            got = run()
        stream.synchronize()

        def no_relaunch(*args, **kwargs):
            raise AssertionError("scorer was relaunched instead of replayed")

        monkeypatch.setattr(shared, "flydsl_pa_mqa_logits_fp4", no_relaunch)
        for counts in shapes[::-1] + shapes:
            bounds = publish(counts, running_bs, max_q)
            graph.replay()
            stream.synchronize()
            check(got, counts, bounds)


@gfx950
def test_v4_fp4_decode_scores_a_dp_padded_batch_wider_than_its_rows(
    single_dcp_rank, monkeypatch
):
    """Under DP a prefilling peer keeps `running_bs` at the group's batch while
    this rank runs only its own rows, so `cu_seqlens_q` carries more sequences
    (empty ones) than the step has rows: an idle rank's one-row dummy against a
    16-request peer. The scorer takes them as they are."""
    publish, run, check = _fp4_decode_scorer(monkeypatch, 4, 768, seed=23, max_bs=16)
    for counts in ([1], [1, 1, 1]):
        bounds = publish(counts, 16, 1)
        torch.cuda.synchronize()
        check(run(), counts, bounds)


@gfx950
def test_v4_fp4_decode_token_graph_serves_every_batch_of_its_rows(
    single_dcp_rank, monkeypatch
):
    """A token graph records the scorer once for its rows and breaks at the
    logits (`_fp4_band_logits`), whose launch is planned from the live
    step's sequences. So the one recording serves every batch those rows can
    hold -- any sequence count, any query span -- while the top-k replays
    from the graph."""
    from atom.model_ops.indexer import score as shared
    from atom.utils.region_graph import _record_segments

    rows = 32
    publish, run, check = _fp4_decode_scorer(
        monkeypatch, rows, 768, seed=29, max_bs=rows
    )
    layouts = [
        ([4] * 8, 8, 4),
        ([1] * 32, 32, 1),
        ([2, 1] * 8, 16, 2),
        ([3, 1] * 4, 8, 3),
        ([], 8, 4),
    ]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        publish(*layouts[0])
        for _ in range(3):
            run()
        stream.synchronize()
        segments, got = _record_segments(run)
        stream.synchronize()
        assert segments.num_segments == 2

        def no_relaunch(*args, **kwargs):
            raise AssertionError("top-k was relaunched instead of replayed")

        monkeypatch.setattr(shared, "top_k_per_row_decode", no_relaunch)
        for counts, running_bs, max_q in layouts[::-1] + layouts:
            bounds = publish(counts, running_bs, max_q)
            segments.replay()
            stream.synchronize()
            check(got, counts, bounds)


def test_dcp_prefill_preserves_opus_rows_and_all_four_exponents(monkeypatch):
    from atom.model_ops.indexer import indexer_forward

    torch.manual_seed(17)
    data = torch.randint(0, 256, (4, 4, 64, 16), dtype=torch.uint8)
    natural_scale = torch.randint(0, 256, (4, 64, 4), dtype=torch.uint8)
    scale = (
        natural_scale.reshape(4, 2, 32, 2, 2)
        .permute(0, 4, 2, 3, 1)
        .contiguous()
        .reshape(4, 2, 32, 4)
    )
    src = torch.randperm(256)[:64]
    gather = torch.arange(128).reshape(2, 64).T.flatten()
    dst = torch.arange(128)
    monkeypatch.setattr(
        indexer_forward,
        "get_dcp_group",
        lambda: SimpleNamespace(all_gather=lambda t, dim: torch.cat((t, t), dim=dim)),
    )
    staged, ss = indexer_forward._dcp_stage_indexer_fp4_prefill(
        data,
        scale,
        SimpleNamespace(
            dcp_indexer_fp4_read_page=src // 64,
            dcp_indexer_fp4_read_row=src % 64,
            dcp_indexer_fp4_read_scale_at=fp4_scale_byte(src[:, None], torch.arange(4)),
            dcp_indexer_gather_index=gather,
            dcp_indexer_fp4_stage_page=dst // 64,
            dcp_indexer_fp4_stage_row=dst % 64,
            dcp_indexer_fp4_stage_scale_at=fp4_scale_byte(
                dst[:, None], torch.arange(4)
            ),
            dcp_indexer_fp4_stage_pages=2,
        ),
        "mfma",
    )
    source = src[gather % 64]
    assert torch.equal(
        staged[dst // 64, :, dst % 64, :], data[source // 64, :, source % 64, :]
    )
    unpacked = (
        ss.reshape(2, 2, 32, 2, 2).permute(0, 4, 2, 3, 1).contiguous().reshape(128, 4)
    )
    assert torch.equal(unpacked, natural_scale.reshape(-1, 4)[source])


@pytest.mark.parametrize(
    "layout,rope,fp4",
    [
        ("flydsl", 64, False),
        ("flydsl", 64, True),
        ("opus", 0, True),
        ("opus", 64, True),
    ],
)
@pytest.mark.parametrize("dcp", [1, 8])
def test_hip_writer_adapter_preserves_outputs_and_dcp_semantics(
    monkeypatch, layout, rope, fp4, dcp
):
    from atom.model_ops import attention_mla

    captured = []
    monkeypatch.setattr(attention_mla, "get_dcp_world_size", lambda: dcp)
    monkeypatch.setattr(
        attention_mla,
        "_indexer_qk_rope_quant_and_cache",
        lambda *args, **kwargs: captured.append((args, kwargs)),
    )
    tensors = tuple(object() for _ in range(12))
    q_scale, k_scale = (object(), object()) if fp4 else (None, None)
    attention_mla.indexer_qk_rope_quant_and_cache(
        *tensors,
        1e-6,
        32,
        "ue8m0",
        0.125,
        q_scale_out=q_scale,
        kv_cache_scale=k_scale,
        scale_layout=layout,
        rope_dim=rope,
    )
    assert len(captured) == 1
    args, kwargs = captured[0]
    assert all(actual is original for actual, original in zip(args[:12], tensors))
    if fp4:
        assert kwargs["q_scale_out"] is q_scale
        assert kwargs["kv_cache_scale"] is k_scale
    else:
        assert "q_scale_out" not in kwargs and "kv_cache_scale" not in kwargs
    assert kwargs["compute_all_q_rope"] == (layout == "opus" or dcp > 1)
    assert kwargs["scale_layout"] == layout and kwargs["rope_dim"] == rope


class _LoopbackNic:
    """Mooncake's RDMA write without Mooncake: copy each descriptor between
    the device tensors that hold its addresses."""

    def __init__(self, tensors):
        self.spans = [(t.data_ptr(), t.view(torch.uint8).view(-1)) for t in tensors]
        self.labels = []

    def _at(self, addr, num_bytes):
        for base, flat in self.spans:
            if base <= addr and addr + num_bytes <= base + flat.numel():
                return flat[addr - base : addr - base + num_bytes]
        raise AssertionError(f"address {addr:#x}+{num_bytes} outside every buffer")

    def write(
        self, _target, src, dst, sizes, _req, label, *, engine=None, deadline=None
    ):
        for s, d, n in zip(src, dst, sizes):
            self._at(d, n).copy_(self._at(s, n))
        # Synchronous like the real write: the staging slot is reused next.
        torch.cuda.current_stream().synchronize()
        self.labels.append(label)
        return True


@gfx950
@pytest.mark.parametrize("dcp_rank", [0, 1, 2, 3])
def test_pd_fp4_index_planes_land_the_shard_the_consumer_writer_writes(
    single_dcp_rank, dcp_rank
):
    """P/D of the FP4 index, P unsharded (DCP1), D DCP4 interleave 1.

    The producer's writer fills its paged FP4 data and e8m0 planes for a
    prompt; the real `AiterMLAMetadataBuilder` publishes them and builds the
    index staging; the real Mooncake connector stages both planes onto rank
    `dcp_rank`'s shard plan and writes them through a loopback NIC. What lands
    on D must be byte-for-byte what D's own writer writes for the tokens that
    rank owns (token `t` at local token `t // 4` where `t % 4 == dcp_rank`),
    rows past the prompt zero -- so a misplaced row, a scale swizzle
    applied wrong or a scale left behind all fail here.
    """
    import threading

    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc
    from atom.model_ops.attentions.aiter_mla import AiterMLAMetadataBuilder
    from atom.model_ops.attentions.mla_kv_pool import MlaKvPool

    device = torch.device("cuda", torch.cuda.current_device())
    dcp_size, seed = 4, 11
    src_ids, dst_ids = [6, 1, 4, 0, 7], [3, 0]
    num_src_blocks, num_dst_blocks = 8, 4
    prompt_len = len(src_ids) * _BLOCK - 17
    token = torch.arange(prompt_len, device="cuda")

    # Producer: the prompt's blocks, written by the production writer.
    src_table = torch.tensor(src_ids, device="cuda")
    p_slots = src_table[token // _BLOCK] * _BLOCK + token % _BLOCK
    torch.manual_seed(seed)
    *_, p_cache, p_scale = _fused_fp4(p_slots, token, num_src_blocks)
    # Consumer reference: the same rows, written by D's writer to its shard.
    dst_table = torch.tensor(dst_ids, device="cuda")
    local = token // dcp_size
    d_slots = torch.where(
        token % dcp_size == dcp_rank,
        dst_table[local // _BLOCK] * _BLOCK + local % _BLOCK,
        -1,
    )
    torch.manual_seed(seed)
    *_, want_cache, want_scale = _fused_fp4(d_slots, token, num_dst_blocks)

    pool = MlaKvPool(
        layers=1,
        block_size=_BLOCK,
        entry_dim=8,
        kv_dtype=torch.bfloat16,
        index_layers=1,
        index_rows_per_block=_BLOCK,
        index_head_dim=HEAD_DIM,
        index_fp4=True,
    )
    pool.allocate(num_src_blocks, device)
    pool.layer("index", 0).copy_(p_cache)
    pool.layer("index_scale", 0).copy_(p_scale)
    pool.layer("kv", 0).view(torch.uint8).random_(0, 256)
    builder = AiterMLAMetadataBuilder.__new__(AiterMLAMetadataBuilder)
    builder.model_runner = SimpleNamespace(
        config=SimpleNamespace(
            tensor_parallel_size=1,
            decode_context_parallel_size=1,
            kv_transfer_config={
                "kv_connector": "mooncake",
                "kv_role": "kv_producer",
                "num_worker_threads": 1,
            },
            kv_cache_block_size=_BLOCK,
            index_cache_layout="preshuffle",
            hf_config=SimpleNamespace(num_hidden_layers=1, index_head_dim=HEAD_DIM),
        )
    )
    builder.kv_pool = pool
    builder._indexer_fp4 = True
    builder.dcp_world_size = 1
    transfer = builder.get_kv_transfer_tensors()
    transfer.set_block_count(num_src_blocks)
    regions = transfer.block_regions
    assert [r.semantic_role for r in regions] == [
        "mla.kv",
        "dsa.index_cache",
        "dsa.index_scale",
    ]

    conn = object.__new__(mc.MooncakeConnector)
    conn.tp_size = conn.dcp_size = 1
    conn.block_size = _BLOCK
    conn.kv_caches_base_addr = [r.base_addr for r in regions]
    conn._per_block_bytes_list = [r.unit_bytes for r in regions]
    conn._block_region_roles = [r.semantic_role for r in regions]
    conn._block_region_consumer_indices = None
    conn._block_unit_specs = None
    conn._block_head_major_runs = ()
    conn._unit_layout = None
    conn._consumer_region_map = lambda *_a, **_k: [0, 1, 2]
    conn._kv_staging = None
    conn._index_staging_chunk_pages = transfer.index_staging_chunk_pages
    conn._index_staging_slots = mc.SlotPool(transfer.index_staging_pool_size)
    conn._prepare_sharded_index = transfer.prepare_sharded_index
    conn._gather_sharded_index = transfer.gather_sharded_index
    conn._cuda_device = device.index
    conn._send_worker_streams = threading.local()
    dst = [
        torch.zeros(num_dst_blocks, r.unit_bytes, dtype=torch.uint8, device=device)
        for r in regions
    ]
    # The staging pool is the builder's own tensor, held by its gather.
    gather = transfer.gather_sharded_index
    staging = gather.__closure__[gather.__code__.co_freevars.index("staging")]
    staging = staging.cell_contents
    assert staging.data_ptr() == transfer.index_staging_region.base_addr
    sources = [pool.layer(name, 0) for name in ("kv", "index", "index_scale")]
    nic = _LoopbackNic(sources + dst + [staging])
    conn._rdma_write = nic.write
    event = torch.cuda.Event()
    event.record()

    assert mc.MooncakeConnector._execute_block_transfer(
        conn,
        {
            "consumer_base_addrs": [t.data_ptr() for t in dst],
            "consumer_num_layers": 1,
            "consumer_region_roles": [r.semantic_role for r in regions],
            "consumer_block_bpb": [r.unit_bytes for r in regions],
            "consumer_dcp_size": dcp_size,
            "consumer_dcp_rank": dcp_rank,
            "consumer_dcp_interleave": 1,
        },
        "consumer:1",
        src_ids,
        dst_ids,
        "req",
        event,
    )
    torch.cuda.synchronize()

    assert nic.labels.count("staged-index") == 2
    got_cache = dst[1].view(num_dst_blocks, *want_cache.shape[1:])
    got_scale = dst[2].view(num_dst_blocks, *want_scale.shape[1:])
    assert want_cache[dst_ids].any() and want_scale[dst_ids].any()
    assert torch.equal(got_cache[dst_ids], want_cache[dst_ids])
    assert torch.equal(got_scale[dst_ids], want_scale[dst_ids])
