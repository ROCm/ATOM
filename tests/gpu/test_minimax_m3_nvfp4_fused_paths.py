# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 NVFP4 sparse KV on gfx1250: the fused paths against the unfused ones.

The NVFP4 attention (gfx1250, aiter's FlyDSL paged decode) folds work into a
launch the layer runs anyway, and each test pins the fused result to the
unfused one:

- the page-128 table: emitted by the top-k selectors (TP decode / prefill, the
  standalone emit after aiter's selector, the parallel prefill selector, the
  indexer-CP merge) against the torch one here;
- o_proj's FP8 input: the paged decode writes it (``quantized_output``) instead of
  the BF16 output plus a per-token quant;
- o_proj's MXFP8 input: likewise, instead of
  the BF16 output plus o_proj's own ``quantize_fp8``;
- the prefill: aiter's plan-free reuse kernel (``ATOM_M3_SPARSE_PREFILL_REUSE``,
  ``pa_sparse_prefill_nvfp4``) instead of the planned paged decode, to rounding.

The table tests are plain Triton: without a GPU they run on the CPU under
``TRITON_INTERPRET=1`` (``TRITON_INTERPRET=1 GPU_ARCHS=gfx1250 pytest --noconftest
...``). The others need a gfx1250 GPU.
"""

import importlib
import os

import pytest
import torch

pytest.importorskip("triton", reason="the kernels are triton")


def _gfx() -> str:
    if not torch.cuda.is_available():
        return ""
    props = torch.cuda.get_device_properties(0)
    return getattr(props, "gcnArchName", "").split(":")[0]


GFX = _gfx()
INTERPRET = os.environ.get("TRITON_INTERPRET") == "1"
DEV = "cuda" if GFX else "cpu"
D, PAGE = 128, 128

table_kernels = pytest.mark.skipif(
    not GFX and not INTERPRET,
    reason="needs a GPU, or TRITON_INTERPRET=1 to run on the CPU",
)
gfx1250_only = pytest.mark.skipif(GFX != "gfx1250", reason="needs a gfx1250 GPU")


@pytest.fixture
def fresh_reuse_impl():
    """The reuse kernel's lookup and keywords are cached from the env: re-read
    them in a test that sets them, and leave no stale entry behind."""
    from atom.model_ops.minimax_m3 import sparse_attn_nvfp4

    sparse_attn_nvfp4._prefill_reuse_ops.cache_clear()
    sparse_attn_nvfp4._prefill_reuse_call.cache_clear()
    yield
    sparse_attn_nvfp4._prefill_reuse_ops.cache_clear()
    sparse_attn_nvfp4._prefill_reuse_call.cache_clear()


def _needs_reuse_kernel():
    """aiter's reuse prefill module (aiter#8459), or skip."""
    pytest.importorskip("aiter.ops.flydsl.pa_sparse_prefill")


def decode_rows(seq_lens, rows, q_rows):
    """(request, causal length) of a uniform verify step's rows: ``q_rows`` a request,
    the last at its full length; a row before the first token has length 0."""
    row = torch.arange(rows, device=seq_lens.device)
    req = row // q_rows
    return req, (seq_lens[req] - q_rows + row % q_rows + 1).clamp(min=0)


def prefill_rows(cu_seqlens_q, prefix_lens, rows):
    """(request, causal length) of a prefill chunk's rows."""
    row = torch.arange(rows, device=cu_seqlens_q.device)
    req = torch.searchsorted(cu_seqlens_q[1:].contiguous(), row, right=True)
    return req, prefix_lens[req] + row - cu_seqlens_q[req] + 1


def page_table(topk_idx, block_table, row_req, row_seq):
    """The paged decode's table ``[rows * Hkv, topk]`` and lengths ``[rows * Hkv]`` of
    a selection: a row's full blocks in selection order, then the block its last token
    is in, as page ``p * Hkv + h``; unused entries 0."""
    hkv, rows, topk = topk_idx.shape
    blk, seq = topk_idx.long(), row_seq.long().view(1, -1, 1)
    last = (seq.clamp(min=1) - 1) // PAGE
    valid = (blk >= 0) & (blk <= last) & (seq > 0)
    tail = valid & (blk == last)
    order = torch.where(tail, 1, torch.where(valid, 0, 2)).argsort(dim=-1, stable=True)
    head = torch.arange(hkv, device=blk.device).view(-1, 1, 1)
    page = block_table.long()[row_req.long().view(1, -1, 1), blk.clamp(min=0)]
    page = torch.where(valid, page * hkv + head, 0).gather(-1, order)
    n_full = (valid & ~tail).sum(-1)
    ctx = n_full * PAGE + torch.where(tail.any(-1), (seq - last * PAGE)[..., 0], 0)
    table = page.transpose(0, 1).reshape(rows * hkv, topk)
    return table.to(torch.int32), ctx.t().reshape(-1).to(torch.int32)


def _block_table(nreq, maxb, seed):
    g = torch.Generator().manual_seed(seed)
    bt = torch.stack(
        [torch.randperm(4 * maxb, generator=g)[:maxb] for _ in range(nreq)]
    )
    return bt.to(torch.int32).to(DEV)


def _check_table(topk_idx, bt, row_req, row_seq, table, ctx, rows):
    want_t, want_c = page_table(topk_idx, bt, row_req, row_seq)
    hkv = topk_idx.shape[0]
    assert torch.equal(ctx[: rows * hkv], want_c[: rows * hkv])
    assert torch.equal(table[: rows * hkv], want_t[: rows * hkv])


@table_kernels
@pytest.mark.parametrize("hkv", [1, 2])
@pytest.mark.parametrize("q_rows", [1, 4])
def test_standalone_emit_is_the_page_table(hkv, q_rows):
    """The emit that follows aiter's selector (and shares the fused selectors'
    row helper), decode-shaped, with requests shorter than the verify window."""
    from atom.model_ops.minimax_m3.index_topk import (
        _alloc_emit,
        _launch_sparse_block_table_emit,
    )
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        NVFP4_PAGES_PER_BLOCK,
    )

    torch.manual_seed(0)
    nreq, topk, maxb = 6, 16, 40
    seq = torch.randint(1, maxb * PAGE, (nreq,), dtype=torch.int32)
    seq[:3] = torch.tensor([1, 2, PAGE + 1], dtype=torch.int32)
    if q_rows > 1:
        seq[0] = 0  # a graph pad request: every row before its first token
    seq = seq.to(DEV)
    rows = nreq * q_rows
    bt = _block_table(nreq, maxb, 1)
    idx = torch.full((hkv, rows, topk), -1, dtype=torch.int32)
    for h in range(hkv):
        for r in range(rows):
            sel = torch.randperm(maxb)[: torch.randint(0, topk + 1, ()).item()]
            idx[h, r, : sel.numel()] = sel.to(torch.int32)
    idx = idx.to(DEV)
    out, args = _alloc_emit(rows, hkv, topk, bt, True, DEV, NVFP4_PAGES_PER_BLOCK)
    _launch_sparse_block_table_emit(
        idx,
        row_starts=seq,
        row_prefix=seq,
        batch=nreq,
        topk=topk,
        block_table=bt,
        emit_args=args,
        num_idx_heads=hkv,
        rows_per_req=q_rows,
        decode_max_q=q_rows,
        block_page_stride=NVFP4_PAGES_PER_BLOCK,
        pages_per_block=NVFP4_PAGES_PER_BLOCK,
    )
    row_req, row_seq = decode_rows(seq, rows, q_rows)
    _check_table(idx, bt, row_req, row_seq, *out, rows)


@table_kernels
@pytest.mark.parametrize("phase", ["decode", "prefill"])
def test_fused_selector_emits_the_page_table(phase):
    """The Triton selector's fused emission over synthetic block scores: the
    same top-k ids as the page-16 emission (and as no emission), and the page
    table ``page_table`` builds from them."""
    from atom.model_ops.minimax_m3.index_topk import (
        DECODE_TOPK_BLOCK_SIZE_K,
        DECODE_TOPK_NUM_WARPS,
        PAGES_PER_SPARSE_BLOCK,
        PREFILL_TOPK_NUM_WARPS,
        _alloc_emit,
        _launch_select,
        _prefill_topk_block_size_k,
    )
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        NVFP4_PAGES_PER_BLOCK,
    )

    torch.manual_seed(1)
    topk, init_blocks, local_blocks, maxb = 16, 1, 2, 64
    if phase == "decode":
        nreq, q_rows = 5, 4
        seq = torch.randint(1, maxb * PAGE, (nreq,), dtype=torch.int32).to(DEV)
        rows = nreq * q_rows
        starts = prefix = seq
        decode_max_q, block_k, warps = (
            q_rows,
            DECODE_TOPK_BLOCK_SIZE_K,
            DECODE_TOPK_NUM_WARPS,
        )
        row_req, row_seq = decode_rows(seq, rows, q_rows)
    else:
        qlens = torch.tensor([3, 130, 1, 40])
        nreq = qlens.numel()
        prefix = torch.tensor([0, 900, 5000, 7900], dtype=torch.int32).to(DEV)
        starts = torch.cat([torch.zeros(1), qlens.cumsum(0)]).to(torch.int32).to(DEV)
        rows, q_rows = int(qlens.sum()), int(qlens.max())
        decode_max_q, block_k, warps = (
            0,
            _prefill_topk_block_size_k(maxb),
            PREFILL_TOPK_NUM_WARPS,
        )
        row_req, row_seq = prefill_rows(starts, prefix, rows)
    bt = _block_table(nreq, maxb, 2)
    score = torch.randn(1, rows, maxb, dtype=torch.float32).to(DEV)

    def select(emit, ppb):
        idx = torch.empty((1, rows, topk), dtype=torch.int32, device=DEV)
        out, args = _alloc_emit(rows, 1, topk, bt, emit, DEV, ppb)
        _launch_select(
            score, idx, starts, prefix, nreq, topk, init_blocks, local_blocks, bt,
            args, 1, q_rows, decode_max_q, block_k, warps, emit, ppb,
            pages_per_block=ppb,
        )  # fmt: skip
        return idx, out

    idx, (table, ctx) = select(True, NVFP4_PAGES_PER_BLOCK)
    idx16, _ = select(True, PAGES_PER_SPARSE_BLOCK)
    idx0, _ = select(False, PAGES_PER_SPARSE_BLOCK)
    assert torch.equal(idx, idx16) and torch.equal(idx, idx0)
    _check_table(idx, bt, row_req, row_seq, table, ctx, rows)


@table_kernels
def test_parallel_prefill_selector_emits_the_page_table():
    """The two-pass prefill selector keeps its partial keys in the page-16 table;
    the page-128 one is too narrow, so it gets a workspace of its own."""
    from atom.model_ops.minimax_m3.index_topk import (
        PAGES_PER_SPARSE_BLOCK,
        PREFILL_TOPK_MAX_BLOCK_SIZE_K,
        _alloc_emit,
        _launch_parallel_prefill_selector,
    )
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        NVFP4_PAGES_PER_BLOCK,
    )

    torch.manual_seed(2)
    topk, maxb = 16, 2 * PREFILL_TOPK_MAX_BLOCK_SIZE_K + 3
    qlens = torch.tensor([2, 5])
    prefix = torch.tensor([maxb * PAGE - 9, 1000], dtype=torch.int32).to(DEV)
    starts = torch.cat([torch.zeros(1), qlens.cumsum(0)]).to(torch.int32).to(DEV)
    rows = int(qlens.sum())
    bt = _block_table(2, maxb, 3)
    score = torch.randn(1, rows, maxb, dtype=torch.float32).to(DEV)

    def select(ppb):
        idx = torch.empty((1, rows, topk), dtype=torch.int32, device=DEV)
        out, args = _alloc_emit(rows, 1, topk, bt, True, DEV, ppb)
        _launch_parallel_prefill_selector(
            score, idx, starts, prefix, bt, args, int(qlens.max()), topk, 1, 2,
            ppb, pages_per_block=ppb,
        )  # fmt: skip
        return idx, out

    idx, (table, ctx) = select(NVFP4_PAGES_PER_BLOCK)
    idx16, _ = select(PAGES_PER_SPARSE_BLOCK)
    assert torch.equal(idx, idx16)
    row_req, row_seq = prefill_rows(starts, prefix, rows)
    _check_table(idx, bt, row_req, row_seq, table, ctx, rows)


@gfx1250_only
@pytest.mark.parametrize("q_rows", [1, 8])
def test_cp_merge_emits_the_page_table(q_rows):
    """Indexer CP: the candidate merge's emission (the near-term NVFP4 KV + FP8
    index config runs it every decode step)."""
    from atom.model_ops.minimax_m3.indexer_candidate_exchange import (
        local_candidate_keys,
        merge_candidate_keys,
    )
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        NVFP4_PAGES_PER_BLOCK,
    )

    torch.manual_seed(4)
    nreq, topk, maxb, world = 6, 16, 300, 4
    seq = torch.randint(1, maxb * PAGE, (nreq,), dtype=torch.int32, device=DEV)
    seq[0] = 3
    rows = nreq * q_rows
    bt = _block_table(nreq, maxb, 5)
    local = -(-maxb // world)
    keys = []
    for r in range(world):
        scores = torch.randn(1, rows, local, device=DEV)
        keys.append(
            local_candidate_keys(scores, seq, topk, r, world, q_rows, maxb, 1, 2)
        )
    keys = torch.cat(keys)
    idx, table, ctx = merge_candidate_keys(
        keys, bt, seq, topk, 1, 2, q_rows,
        pages_per_block=NVFP4_PAGES_PER_BLOCK,
        block_page_stride=NVFP4_PAGES_PER_BLOCK,
    )  # fmt: skip
    idx16, _, _ = merge_candidate_keys(keys, bt, seq, topk, 1, 2, q_rows)
    assert torch.equal(idx, idx16)
    row_req, row_seq = decode_rows(seq, rows, q_rows)
    _check_table(idx, bt, row_req, row_seq, table, ctx, rows)


@gfx1250_only
@pytest.mark.parametrize("phase", ["decode", "prefill"])
@pytest.mark.parametrize("rows, pad", [(64, 0), (37, 11), (600, 0)])
def test_nvfp4_attention_fp8_output_is_bf16_then_quant(phase, rows, pad, monkeypatch):
    """o_proj's FP8 input from the attention epilogue equals the BF16 output of the
    same split quantized per token, bit for bit (aiter's FP8 page16 test holds the
    epilogue to the same oracle); a padded bucket's extra rows are FP8 zeros with a
    unit descale. Decode rows take the cluster-of-8 split, prefill rows one task
    each, 600 rows aiter's fallback.

    The oracle is the BF16 output that call itself stores (store_output forced on):
    the FP8 split differs from the BF16-only call's (prefill: one task a row instead
    of get_recommended_splits), and a different split merges the softmax in another
    order, so that output differs from it by BF16 rounding. It is checked against it
    with a tolerance only."""
    from aiter import dtypes
    from aiter.ops.quant import dynamic_per_token_scaled_quant

    from atom.model_ops.minimax_m3.nvfp4_kernels.store import kv_nvfp4_store
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        nvfp4_sparse_attention,
    )

    torch.manual_seed(9)
    # the paged decode's epilogue: its BF16 oracle stays on the paged decode too
    monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE", "0")
    blocks, topk, maxb = 4096, 16, 48
    stage = torch.randn(blocks, 2, PAGE, 1, D, device=DEV).to(torch.bfloat16)
    kp = torch.zeros(blocks, 1, PAGE, D // 2, dtype=torch.uint8, device=DEV)
    ks = torch.zeros(blocks, 1, PAGE, D // 16, dtype=torch.uint8, device=DEV)
    vp, vs = torch.zeros_like(kp), torch.zeros_like(ks)
    kv_nvfp4_store(stage, torch.arange(blocks * PAGE, device=DEV), kp, ks, vp, vs)
    seq = torch.randint(PAGE, maxb * PAGE, (rows,), dtype=torch.int32, device=DEV)
    bt = torch.stack([torch.randperm(blocks, device=DEV)[:maxb] for _ in range(rows)])
    bt = bt.to(torch.int32)
    row_req, row_seq = decode_rows(seq, rows, 1)
    idx = torch.full((1, rows, topk), -1, dtype=torch.int32, device=DEV)
    for r in range(rows):
        n = int((row_seq[r] + PAGE - 1) // PAGE)
        sel = torch.randperm(max(n - 1, 1), device=DEV)[: topk - 1]
        idx[0, r, : sel.numel()] = sel.to(torch.int32)
        idx[0, r, topk - 1] = n - 1
    q = torch.randn(rows, 16, D, device=DEV).to(torch.bfloat16)
    table = page_table(idx, bt, row_req, row_seq)
    args = (q, kp, ks, vp, vs, *table, D**-0.5)
    bf16_only = nvfp4_sparse_attention(*args)

    # The module, not the package attribute: aiter.ops.flydsl re-exports the
    # function under the module's name, and _flydsl_attention imports it from
    # the module (`from aiter.ops.flydsl.pa_decode import pa_decode`).
    flydsl_pa = importlib.import_module("aiter.ops.flydsl.pa_decode")
    pa_decode = flydsl_pa.pa_decode

    def keep_bf16(*a, **kw):
        kw["store_output"] = True
        return pa_decode(*a, **kw)

    monkeypatch.setattr(flydsl_pa, "pa_decode", keep_bf16)
    fp8 = torch.full((rows + pad, 16, D), 0x7F, dtype=torch.uint8, device=DEV)
    fp8 = fp8.view(dtypes.fp8)
    scales = torch.full((rows + pad, 1), float("nan"), device=DEV)
    out = nvfp4_sparse_attention(
        *args, quantized_output=fp8, output_scale=scales,
        quantized_direct=phase == "prefill",
    )  # fmt: skip
    ref_q = torch.empty(rows, 16 * D, dtype=dtypes.fp8, device=DEV)
    ref_s = torch.empty(rows, 1, dtype=torch.float32, device=DEV)
    dynamic_per_token_scaled_quant(ref_q, out.view(rows, -1), ref_s)
    torch.cuda.synchronize()
    assert torch.equal(
        fp8[:rows].view(rows, -1).view(torch.uint8), ref_q.view(torch.uint8)
    )
    assert torch.equal(scales[:rows], ref_s)
    assert not fp8[rows:].view(torch.uint8).any()
    assert torch.equal(scales[rows:], torch.ones_like(scales[rows:]))
    torch.testing.assert_close(out, bf16_only, atol=2e-2, rtol=2e-2)


@gfx1250_only
@pytest.mark.parametrize("hkv", [1, 4], ids=["hkv1", "hkv4"])
@pytest.mark.parametrize(
    "phase", ["decode", "prefill", "prefill-reuse", "prefill-reuse-v3mx"]
)
@pytest.mark.parametrize("rows, pad", [(8, 0), (64, 0), (37, 11), (512, 0), (2048, 3)])
def test_nvfp4_attention_mxfp8_output_is_bf16_then_quantize_fp8(
    phase, rows, pad, hkv, monkeypatch, fresh_reuse_impl
):
    """o_proj's MXFP8 input from the attention equals the split path it replaces
    bit for bit: the BF16-only attention, then
    o_proj's own ``quantize_fp8``. The MXFP8 output keeps the BF16 call's split
    (aiter writes it in every output mode), so the oracle is the BF16-only call
    itself, not a re-split one. A padded bucket's extra rows are FP8 zeros with
    E8M0 1.0 scales. ``hkv`` 4: DP x TP1's 64 query heads over 4 KV heads a GPU,
    the (row, kv head) sequences writing the row-major ``[rows, 64 * D]``
    activation. ``prefill``: the paged decode (ATOM_M3_SPARSE_PREFILL_REUSE=0);
    ``prefill-reuse``: the reuse kernel with its defaults (aiter's
    ``M31_PREFILL_CALL``, v3's own MXFP8 store); ``prefill-reuse-v3mx``: v3 at 8
    tokens with ``min_ctas=0``, which keeps these small grids on v3.

    The oracle runs the same kernel: the reuse kernel accumulates a token's pages
    in its tile's union order, so its BF16 rows equal the paged decode's to
    rounding only."""
    from aiter import dtypes

    from atom.model_ops.blockscale import quantize_fp8
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import kv_nvfp4_store
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        nvfp4_sparse_attention,
    )

    torch.manual_seed(11)
    reuse = phase.startswith("prefill-reuse")
    if reuse:
        _needs_reuse_kernel()
    monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_MIN_ROWS", "1")
    monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE", str(int(reuse)))
    for name in ("IMPL", "TQ", "OPTS"):
        monkeypatch.delenv(f"ATOM_M3_SPARSE_PREFILL_REUSE_{name}", raising=False)
    if phase == "prefill-reuse-v3mx":
        monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_IMPL", "v3")
        monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_TQ", "8")
        monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE_OPTS", "min_ctas=0")
    blocks, topk, maxb, heads = 4096 // hkv, 16, 48, 16 * hkv
    stage = torch.randn(blocks, 2, PAGE, hkv, D, device=DEV).to(torch.bfloat16)
    kp = torch.zeros(blocks, hkv, PAGE, D // 2, dtype=torch.uint8, device=DEV)
    ks = torch.zeros(blocks, hkv, PAGE, D // 16, dtype=torch.uint8, device=DEV)
    vp, vs = torch.zeros_like(kp), torch.zeros_like(ks)
    kv_nvfp4_store(stage, torch.arange(blocks * PAGE, device=DEV), kp, ks, vp, vs)
    seq = torch.randint(PAGE, maxb * PAGE, (rows,), dtype=torch.int32, device=DEV)
    bt = torch.randint(0, blocks, (rows, maxb), dtype=torch.int32, device=DEV)
    row_req, row_seq = decode_rows(seq, rows, 1)
    n = (row_seq + PAGE - 1) // PAGE
    # Each kv head its own selection.
    idx = (torch.rand(hkv, rows, topk, device=DEV) * (n[None, :, None] - 1)).int()
    idx[:, :, topk - 1] = n - 1
    q = torch.randn(rows, heads, D, device=DEV).to(torch.bfloat16)
    q[:, ::5] *= 16  # heads of very different output magnitude
    table = page_table(idx, bt, row_req, row_seq)
    args = (q, kp, ks, vp, vs, *table, D**-0.5)
    direct = phase != "decode"
    bf16_only = nvfp4_sparse_attention(*args, quantized_direct=direct)
    ref_q, ref_s = quantize_fp8(bf16_only.view(rows, -1))

    fp8 = torch.full((rows + pad, heads * D), 0x7F, dtype=torch.uint8, device=DEV)
    fp8 = fp8.view(dtypes.fp8)
    scales = torch.full(
        (rows + pad, heads * D // 32), 0xFF, dtype=torch.uint8, device=DEV
    ).view(torch.float8_e8m0fnu)
    nvfp4_sparse_attention(
        *args, quantized_output=fp8, output_scale=scales,
        quantized_direct=direct,
    )  # fmt: skip
    torch.cuda.synchronize()
    assert torch.equal(fp8[:rows].view(torch.uint8), ref_q.view(torch.uint8))
    assert torch.equal(scales[:rows].view(torch.uint8), ref_s.view(torch.uint8))
    assert not fp8[rows:].view(torch.uint8).any()
    assert (scales[rows:].view(torch.uint8) == 127).all()


@gfx1250_only
@pytest.mark.parametrize("hkv", [1, 4], ids=["hkv1", "hkv4"])
@pytest.mark.parametrize(
    "impl, tq, opts",
    [
        ("", 0, ""),
        ("v1", 4, ""),
        ("v2", 2, ""),
        ("v3", 8, "min_ctas=0"),
        ("v3", 8, ""),
    ],
    ids=["default", "v1", "v2", "v3", "v3-min-ctas"],
)
@pytest.mark.parametrize("rows", [256, 2048, 9000])
def test_nvfp4_prefill_reuse_bf16_matches_paged_decode(
    impl, tq, opts, rows, hkv, monkeypatch, fresh_reuse_impl
):
    """The reuse prefill (ATOM_M3_SPARSE_PREFILL_REUSE; ``default``: unset
    ``_IMPL`` / ``_TQ``, aiter's M3.1 call, v3 at 8 tokens a tile) against the
    paged decode it replaces, BF16 output, to rounding: a token's pages
    accumulate in its tile's union order, and v3's PV runs on FP16 operands.
    ``v3`` keeps these grids on v3 (``min_ctas=0``); ``v3-min-ctas`` and
    ``default`` let aiter pick (v2 on grids under its ``min_ctas`` v3 CTAs)."""
    _needs_reuse_kernel()
    from atom.model_ops.minimax_m3.nvfp4_kernels.store import kv_nvfp4_store
    from atom.model_ops.minimax_m3.sparse_attn_nvfp4 import (
        nvfp4_sparse_attention,
    )

    torch.manual_seed(13)
    for name, value in (("IMPL", impl), ("TQ", str(tq)), ("OPTS", opts)):
        monkeypatch.setenv(f"ATOM_M3_SPARSE_PREFILL_REUSE_{name}", value)
    blocks, topk, heads = 4096 // hkv, 16, 16 * hkv
    stage = torch.randn(blocks, 2, PAGE, hkv, D, device=DEV).to(torch.bfloat16)
    kp = torch.zeros(blocks, hkv, PAGE, D // 2, dtype=torch.uint8, device=DEV)
    ks = torch.zeros(blocks, hkv, PAGE, D // 16, dtype=torch.uint8, device=DEV)
    vp, vs = torch.zeros_like(kp), torch.zeros_like(ks)
    kv_nvfp4_store(stage, torch.arange(blocks * PAGE, device=DEV), kp, ks, vp, vs)
    # Prefill rows of three requests (cached prefix + new tokens), each with its
    # own block table (distinct pages). A request's tokens share most of their
    # picks (a request-wide preference, one in eight re-drawn per token), so
    # the tiles' unions are small and v3's shared ring runs; a token's picks
    # are distinct earlier blocks, its tail block last.
    nreq = 3
    cu = torch.tensor([0, rows // 3, 2 * rows // 3, rows], device=DEV)
    prefix = torch.tensor([3000, 500, 7000], device=DEV)
    row_req, row_seq = prefill_rows(cu, prefix, rows)
    maxb = int((prefix.max() + rows + PAGE - 1) // PAGE) + 1
    bt = torch.stack([torch.randperm(blocks, device=DEV)[:maxb] for _ in range(nreq)])
    bt = bt.to(torch.int32)
    full = (row_seq + PAGE - 1) // PAGE - 1  # earlier full blocks a token sees
    pref = torch.rand(hkv, nreq, maxb, device=DEV)[:, row_req.long()]
    redraw = torch.rand(hkv, rows, maxb, device=DEV) < 0.125
    key = torch.where(redraw, torch.rand(hkv, rows, maxb, device=DEV), pref)
    blk = torch.arange(maxb, device=DEV)
    key = key.masked_fill(blk >= full[None, :, None], 2.0)
    order = key.argsort(-1)[..., : topk - 1]
    idx = torch.full((hkv, rows, topk), -1, dtype=torch.int32, device=DEV)
    idx[..., : topk - 1] = torch.where(order < full[None, :, None], order, -1)
    idx[..., topk - 1] = full
    q = torch.randn(rows, heads, D, device=DEV).to(torch.bfloat16)
    q[:, ::5] *= 16
    table = page_table(idx, bt, row_req, row_seq)
    args = (q, kp, ks, vp, vs, *table, D**-0.5)
    monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE", "0")
    paged = nvfp4_sparse_attention(*args, quantized_direct=True)
    monkeypatch.setenv("ATOM_M3_SPARSE_PREFILL_REUSE", "1")
    reuse = nvfp4_sparse_attention(*args, quantized_direct=True)
    torch.cuda.synchronize()
    assert reuse.isfinite().all()
    torch.testing.assert_close(reuse, paged, atol=3e-2, rtol=3e-2)
