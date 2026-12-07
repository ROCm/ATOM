# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""GPU: a sliding-window layer that reads the SWA window pool gives the attention
output of the single pool, bit for bit.

The real `PagedAttentionImpl` of a gpt-oss shaped layer (64 query heads over 8 KV
heads of 64, a 128-token window, attention sinks, rotary embedding) runs twice per
step, through its own `rope_cache` and the decode / prefill kernel it dispatches to:

  reference  every position of the sequence has a page in a pool of every block
             (what the engine does without the window pool);
  window     the layer's pool holds a few dozen pages, `swa_map[block]` names the
             page of each block inside the window and every other entry of it is
             garbage that points at pages other "requests" scribble on; the
             recycled pages of blocks that slid out are overwritten with foreign,
             finite KV.

Same inputs, same kernels, so the outputs must be equal: nothing outside the window
may reach the result, through the paged decode, through the prefix gather of a
chunked prefill, or through a speculative-verify step. The same is run for a
Muse Spark shaped layer (128 query heads over 16 KV heads of 64, a 2048-token
window, no sinks), on the stock class and on `MuseSparkPagedAttention` (bf16 KV,
whose cache write is the fused RoPE kernel). The scheduler-side
bookkeeping that keeps the pages right is in `test_swa_window_pool.py`; the tables
the builder derives from `swa_map` are in `test_swa_window_pool_builder.py`.
"""

import math
import random
from types import SimpleNamespace

import pytest
import torch
from aiter_stub import gpu_stack_missing

_missing = gpu_stack_missing()
if _missing is not None:
    pytest.skip(_missing, allow_module_level=True)

import aiter

from atom.model_ops.attention_mha import PagedAttentionImpl
from atom.model_ops.attentions.mha_kv_pool import MhaKvPool
from atom.model_ops.rotary_embedding import get_rope
from atom.models.muse_spark_attention import MuseSparkPagedAttention

DEVICE = "cuda"
HEADS, KV_HEADS, HEAD_DIM = 64, 8, 64
BLOCK = 16
WINDOW = 128
# Rows of a speculative-verify step; the unified-attention case below sets 8.
VERIFY_ROWS = 3


def _pool(blocks, kv_dtype, kv_heads=KV_HEADS):
    pool = MhaKvPool(
        layers=1,
        block_size=BLOCK,
        num_kv_heads=kv_heads,
        head_dim=HEAD_DIM,
        kv_dtype=kv_dtype,
    )
    pool.allocate(
        blocks,
        DEVICE,
        buf=torch.zeros(pool.pool_bytes(blocks), dtype=torch.uint8, device=DEVICE),
    )
    return pool


def _scribble(pool, pages):
    """Foreign, finite KV in `pages` (another request's data, a recycled page)."""
    k, v = pool.kv_views(0)
    for view in (k, v):
        if view.dtype == torch.bfloat16:
            view[list(pages)] = torch.randn_like(
                view[list(pages)], dtype=torch.float32
            ).to(torch.bfloat16)
        else:  # fp8: finite bytes only (0x7f / 0xff are NaN)
            raw = view.view(torch.uint8)
            raw[list(pages)] = torch.randint(
                0, 0x78, raw[list(pages)].shape, dtype=torch.uint8, device=DEVICE
            )


class _Layer:
    """One layer, its pool and the metadata of a step, as the builder hands them."""

    def __init__(self, kv_dtype, kv_name, blocks, sinks, shape=None):
        shape = shape or GPT_OSS
        self.heads, self.kv_heads = shape["heads"], shape["kv_heads"]
        self.window = shape["window"]
        rope = get_rope(HEAD_DIM, HEAD_DIM, 8192, shape["theta"]).to(
            DEVICE, dtype=torch.bfloat16
        )
        extra = {}
        impl_cls = PagedAttentionImpl
        if shape.get("muse_class"):
            impl_cls = MuseSparkPagedAttention
            extra = {"muse_q_scale": 5.4730064863875, "muse_norm_eps": 1e-5}
            if shape.get("muse_reuse_v"):
                extra["muse_reuse_v"] = True
        self.muse_class = impl_cls is MuseSparkPagedAttention
        self.impl = impl_cls(
            self.heads,
            HEAD_DIM,
            HEAD_DIM**-0.5,
            self.kv_heads,
            None,
            sliding_window=self.window,
            kv_cache_dtype=kv_name,
            sinks=sinks,
            rotary_emb=rope,
            layer_num=0,
            **extra,
        )
        self.pool = _pool(blocks, kv_dtype, self.kv_heads)
        k, v = self.pool.kv_views(0)
        scales = self.pool.scale_views(0) if self.pool.scale_fields else (None, None)
        self.cache = SimpleNamespace(
            k_cache=k, v_cache=v, k_scale=scales[0], v_scale=scales[1]
        )

    def inputs(self, n):
        """What the model hands its attention layer for `n` tokens: separate Q,
        K, V and, for the Muse class, the packed QKV its fused kernel reads."""
        qkv = torch.randn(
            n,
            (self.heads + 2 * self.kv_heads) * HEAD_DIM,
            device=DEVICE,
            dtype=torch.bfloat16,
        )
        q, k, v = torch.split(
            qkv,
            [
                self.heads * HEAD_DIM,
                self.kv_heads * HEAD_DIM,
                self.kv_heads * HEAD_DIM,
            ],
            dim=-1,
        )
        shape = (n, -1, HEAD_DIM)
        return qkv, q.reshape(shape), k.reshape(shape), v.reshape(shape)

    def run(self, qkv, q, k, v, positions, meta, *, prefill):
        ctx = SimpleNamespace(
            attn_metadata=meta,
            kv_cache_data={"layer_0": self.cache},
            context=SimpleNamespace(
                is_prefill=prefill, is_dummy_run=False, scheduled_bs=1
            ),
        )
        qkv, q, k, v = (t.clone() for t in (qkv, q, k, v))
        q, k, v, kc, vc, ks, vs = self.impl.rope_cache(
            q, k, v, qkv if self.muse_class else None, positions, ctx
        )
        attend = self.impl.dispatch_backend(ctx, q, k, v)
        return attend(q, k, v, kc, vc, ks, vs, ctx).clone()


def _meta(*, slots, tables, context, n, prefill, has_cached):
    i32 = {"dtype": torch.int32, "device": DEVICE}
    meta = SimpleNamespace(
        slot_mapping=torch.as_tensor(slots, dtype=torch.int64, device=DEVICE),
        block_tables=torch.as_tensor([tables], **i32),
        context_lens=torch.as_tensor([context], **i32),
        cu_seqlens_q=torch.as_tensor([0, n], **i32),
        cu_seqlens_k=torch.as_tensor([0, context], **i32),
        max_seqlen_q=n,
        max_seqlen_k=context,
        min_seqlen_q=0,
        dropout_p=0.0,
        has_cached=has_cached,
        total_kv=context,
        seq_starts=torch.zeros(1, **i32),
        batch_id_per_k_token=torch.zeros(context, **i32),
        num_cached_tokens=None,
        flydsl_work_plan=None,
        slot_mapping_swa=None,
        block_tables_swa=None,
    )
    return meta


class _Window:
    """What the scheduler's manager and the builder do for one sequence."""

    def __init__(self, virtual_blocks, pages):
        self.map = torch.randint(
            1, pages, (virtual_blocks,), dtype=torch.int32, device=DEVICE
        )  # garbage everywhere
        self.pages = pages
        self.live = {}
        self.free = list(range(1, pages))
        random.shuffle(self.free)

    def assign(self, lo, hi, blocks):
        for b in range(lo, hi + 1):
            if b not in self.live:
                self.live[b] = self.free.pop()
        ids = torch.tensor(
            [blocks[b] for b in self.live], dtype=torch.long, device=DEVICE
        )
        self.map[ids] = torch.tensor(
            list(self.live.values()), dtype=torch.int32, device=DEVICE
        )

    def release_below(self, block):
        for b in [b for b in self.live if b < block]:
            self.free.append(self.live.pop(b))

    def slots(self, slots):
        s = torch.as_tensor(slots, dtype=torch.int64, device=DEVICE)
        return self.map[s // BLOCK].long() * BLOCK + s % BLOCK

    def tables(self, blocks):
        return self.map[torch.as_tensor(blocks, dtype=torch.long, device=DEVICE)]


GPT_OSS = {
    "heads": HEADS,
    "kv_heads": KV_HEADS,
    "window": WINDOW,
    "theta": 10000.0,
    "sinks": True,
}
MUSE_SPARK = {
    "heads": 128,
    "kv_heads": 16,
    "window": 2048,
    "theta": 500000.0,
    "sinks": False,
}


def _run_case(total, chunks, verify, kv_dtype, kv_name, shape=None):
    shape = shape or GPT_OSS
    window_tokens = shape["window"]
    nblk = math.ceil((total + 32) / BLOCK) + 2
    blocks = torch.randperm(nblk * 3)[:nblk].tolist()  # not contiguous, like the pool
    sinks = (
        torch.randn(shape["heads"], device=DEVICE, dtype=torch.float32)
        if shape["sinks"]
        else None
    )
    ref = _Layer(kv_dtype, kv_name, nblk * 3, sinks, shape)
    # a chunk's pages, the window behind it and a few to recycle
    pages = math.ceil(max(chunks) / BLOCK) + window_tokens // BLOCK + 12
    win = _Layer(kv_dtype, kv_name, pages, sinks, shape)
    win.impl.swa_pool = True
    window = _Window(nblk * 3, pages)
    _scribble(win.pool, range(pages))
    steps = (
        [(c, "prefill") for c in chunks]
        + [(1, "decode")] * 6
        + [(VERIFY_ROWS, "verify")] * verify
    )
    pos = bad = 0
    for n, kind in steps:
        s, e = pos, pos + n
        torch.manual_seed(s)
        qkv, q, k, v = ref.inputs(n)
        positions = torch.arange(s, e, device=DEVICE)
        slots = [blocks[p // BLOCK] * BLOCK + p % BLOCK for p in range(s, e)]
        prefill = kind == "prefill"
        cached = prefill and s > 0
        # the reference: its own pool, the engine's tables
        m_ref = _meta(
            slots=slots,
            tables=blocks,
            context=e,
            n=n,
            prefill=prefill,
            has_cached=cached,
        )
        o_ref = ref.run(qkv, q, k, v, positions, m_ref, prefill=prefill)
        # the window pool: the blocks of this step's window own pages, the rest of
        # the map stays garbage, and the layer is handed the window tables
        window.assign(max(0, s - window_tokens + 1) // BLOCK, (e - 1) // BLOCK, blocks)
        m_win = _meta(
            slots=slots,
            tables=blocks,
            context=e,
            n=n,
            prefill=prefill,
            has_cached=cached,
        )
        m_win.slot_mapping_swa = window.slots(slots)
        m_win.block_tables_swa = window.tables(blocks).unsqueeze(0).contiguous()
        o_win = win.run(qkv, q, k, v, positions, m_win, prefill=prefill)
        if not torch.equal(o_ref, o_win):
            bad += 1
            delta = (o_ref.float() - o_win.float()).abs().max().item()
            print(f"MISMATCH {kind} s={s} n={n} max|d|={delta}")
        pos = e
        window.release_below(max(0, pos - window_tokens + 1) // BLOCK)
        # a page given back is somebody else's before the next step
        _scribble(win.pool, window.free[-8:])
    return bad, len(steps)


CASES = [
    ("shorter than the window", 100, [100], 1),
    ("one chunk past the window", 700, [700], 2),
    ("chunked 256", 2048, [256] * 8, 2),
    ("odd chunks", 1777, [100, 333, 500, 844], 2),
    ("chunk past a block multiple", 4100, [2048, 2052], 2),
]


@pytest.mark.parametrize(
    "kv_name, kv_dtype",
    [("bf16", torch.bfloat16), ("fp8", aiter.dtypes.fp8)],
)
@pytest.mark.parametrize("name, total, chunks, verify", CASES)
def test_the_window_pool_reads_what_the_single_pool_reads(
    name, total, chunks, verify, kv_name, kv_dtype
):
    random.seed(total)
    bad, steps = _run_case(total, chunks, verify, kv_dtype, kv_name)
    assert bad == 0, f"{bad} of {steps} steps differ"


MUSE_CASES = [
    ("shorter than the window", 1500, [1500], 1),
    ("one chunk past the window", 3000, [3000], 2),
    ("chunked 512", 4096, [512] * 8, 2),
    ("odd chunks", 5000, [700, 1333, 1500, 1467], 2),
    ("chunk past a block multiple", 4300, [2048, 2252], 2),
]


@pytest.mark.parametrize(
    "kv_name, kv_dtype, muse_class",
    [
        ("bf16", torch.bfloat16, False),
        ("fp8", aiter.dtypes.fp8, False),
        ("bf16", torch.bfloat16, True),
    ],
    ids=["stock-bf16", "stock-fp8", "muse-class-bf16"],
)
@pytest.mark.parametrize("name, total, chunks, verify", MUSE_CASES)
def test_a_muse_spark_layer_reads_what_the_single_pool_reads(
    name, total, chunks, verify, kv_name, kv_dtype, muse_class
):
    random.seed(total)
    shape = dict(MUSE_SPARK, muse_class=muse_class)
    bad, steps = _run_case(total, chunks, verify, kv_dtype, kv_name, shape)
    assert bad == 0, f"{bad} of {steps} steps differ"


def test_the_table_kernel_gives_the_arithmetic_the_host_tests_check():
    """`_swa_expand` on the device (one Triton launch) and on host tensors (torch) are the same function."""
    from atom.model_ops.attentions import aiter_attention

    blocks, max_bs, cols_full, tokens = 5000, 40, 700, 4096
    gen = torch.Generator().manual_seed(0)

    def builder(device):
        b = object.__new__(aiter_attention.AiterAttentionMetadataBuilder)
        b.model_runner = SimpleNamespace(block_size=BLOCK)
        b._swa_map = torch.randint(0, 900, (blocks,), generator=gen, dtype=torch.int32)
        b._swa_block_tables = torch.full((max_bs, cols_full), -5, dtype=torch.int32)
        b._swa_slots = torch.full((tokens,), -5, dtype=torch.int64)
        return b

    host = builder("cpu")
    dev = builder(DEVICE)
    dev._swa_map = host._swa_map.to(DEVICE)
    dev._swa_block_tables = host._swa_block_tables.to(DEVICE)
    dev._swa_slots = host._swa_slots.to(DEVICE)

    def meta(table, slots, max_k):
        return SimpleNamespace(
            slot_mapping=slots,
            block_tables=table,
            max_seqlen_k=max_k,
            slot_mapping_swa=None,
            block_tables_swa=None,
        )

    for rows, n, max_k in ((1, 1, 17), (9, 70, 3000), (40, 4000, 9000), (3, 5, 128)):
        table = torch.randint(
            0, blocks, (rows, cols_full), generator=gen, dtype=torch.int32
        )
        slots = torch.randint(
            -1, blocks * BLOCK, (n,), generator=gen, dtype=torch.int64
        )

        m_host = meta(table, slots, max_k)
        m_dev = meta(table.to(DEVICE), slots.to(DEVICE), max_k)
        host._swa_expand(m_host)
        dev._swa_expand(m_dev)
        assert torch.equal(m_host.slot_mapping_swa, m_dev.slot_mapping_swa.cpu())
        cols = min(cols_full, -(-max_k // BLOCK) + 1)
        assert torch.equal(
            m_host.block_tables_swa[:, :cols], m_dev.block_tables_swa.cpu()[:, :cols]
        )
    # a step with no table (a prefill that reads no cache) still maps its slots
    m_dev = meta(None, slots.to(DEVICE), max_k)
    dev._swa_expand(m_dev)
    assert m_dev.block_tables_swa is None
    assert (m_dev.slot_mapping_swa == m_host.slot_mapping_swa.to(DEVICE)).all()


@pytest.mark.parametrize(
    "muse_class", [False, True], ids=["stock-bf16", "muse-class-bf16-reuse-v"]
)
@pytest.mark.parametrize("name, total, chunks, verify", MUSE_CASES)
def test_a_muse_spark_layer_under_unified_attention_reads_what_the_single_pool_reads(
    name, total, chunks, verify, muse_class, monkeypatch
):
    """Muse Spark's gfx1250 recipe: unified attention over the SHUFFLE pool with
    64-token blocks (the scheduler's and the kernel's), bf16 KV, the fused cache
    write reusing V, and the 8-row verify step of a 7-token DSpark proposal."""
    monkeypatch.setenv("ATOM_USE_UNIFIED_ATTN", "1")
    monkeypatch.setenv("ATOM_FORCE_ATTN_TRITON", "1")
    monkeypatch.setitem(globals(), "BLOCK", 64)
    monkeypatch.setitem(globals(), "VERIFY_ROWS", 8)
    random.seed(total)
    shape = dict(MUSE_SPARK, muse_class=muse_class, muse_reuse_v=muse_class)
    bad, steps = _run_case(total, chunks, verify, torch.bfloat16, "bf16", shape)
    assert bad == 0, f"{bad} of {steps} steps differ"
