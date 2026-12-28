# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""Page-table read of a DSpark block over a FLASH-layout `MhaKvPool`.

The caller writes the block's own T rows into the pool before the read, so
request ``b``'s pool rows are keys ``[0, kv_lens[b])`` and every block row
attends all of them. Key ``t`` sits at slot
``block_tables[b, t // E] * E + t % E``, where ``E`` is the pool's entry span
(`MhaKvPool.fa_views`). The read takes exactly that, so the caller builds no
``kv_indptr``/``kv_indices`` stream for it.

`DSparkGQABlockAttention` is aiter's ``unified_attention`` -- the kernel
`PagedAttentionImpl.paged_attention_unified` already decodes through -- on the
FOLDED query ``[bs, HKV * T * G, D]`` with ``max_seqlen_q = 1``. That kernel
asserts ``causal``, and with one query row per sequence the causal mask admits
every key ``< seqused_k``, which is the block's bidirectional mask exactly. The
fold puts a request's T block rows and its G query heads per KV head on one KV
head, so one KV tile serves all ``T * G`` of them, and the all-decode launch is
the split-KV grid, so a long context is spread over segments instead of walked
by one program. The block rows come back out of the pool with the prefix, so
over an fp8 pool they are read quantized.

Over an fp8 pool the query is cast to the pool's dtype only where aiter's own
Gluon gate (``unified_attention_gluon_supported``) accepts this read with q in
that dtype, because Gluon needs q and KV in one dtype; anywhere else the cast
would quantize q for nothing. aiter answers per architecture, and the read
asks once, when it is built. The cast is clamped to the fp8 range first, since
a plain cast turns an out-of-range value into NaN. On gfx1250 the 3D Gluon
path needs ``shuffled_kv_cache``, which this FLASH-layout pool is not, so
aiter's answer there is False and q stays bf16.
"""

from __future__ import annotations

import weakref

import torch
from aiter.ops.triton.attention import unified_attention as ua

from atom.spec_decode.dspark_fused_prep import ring_block_launch, ring_block_meta
from atom.spec_decode.dspark_window_ring import window_table_cols
from atom.utils import envs


def gluon_takes_pool_dtype_q(
    head_size: int, block_size: int, kv_dtype: torch.dtype
) -> bool:
    """Whether aiter's Gluon gate accepts this read with q in ``kv_dtype``.

    Asked through aiter's architecture-neutral gate
    (``unified_attention_gluon_supported``) with what the read fixes, as
    `DSparkGQABlockAttention.__call__` passes it: q and the pool in
    ``kv_dtype``, the pool's head and entry sizes, a FLASH-layout (unshuffled)
    pool, one query row per sequence, and no softcap, ALiBi slopes or qq bias.
    """
    return bool(
        ua.unified_attention_gluon_supported(
            q_dtype=kv_dtype,
            kv_cache_dtype=kv_dtype,
            head_size=head_size,
            block_size=block_size,
            head_size_v=head_size,
            shuffled_kv_cache=False,
            softcap=0.0,
            use_alibi_slopes=False,
            use_qq_bias=False,
            all_decode=True,
        )
    )


def _check_pool(read, k_cache, v_cache) -> None:
    built = (read.block_size, read.num_kv_heads, read.head_size)
    for name, cache in (("K", k_cache), ("V", v_cache)):
        if (tuple(cache.shape[1:]), cache.dtype) != (built, read.kv_dtype):
            raise ValueError(
                f"the DSpark block read was built for [entries, *{built}] in "
                f"{read.kv_dtype}, but is bound to a {name} cache of "
                f"{tuple(cache.shape)} in {cache.dtype}"
            )


def fold_block_queries(
    q: torch.Tensor, bs: int, num_kv_heads: int, out: torch.Tensor | None = None
) -> torch.Tensor:
    """``[bs * T, HQ, D]`` -> ``[bs, HKV * T * G, D]``, KV-head-major.

    `unified_attention` maps query head ``h`` to KV head
    ``h // num_queries_per_kv``, so every row sharing a KV head has to be
    contiguous in the head axis: ``(kv_head, t, g)``. Query head ``h`` of a
    GQA layer is ``(h // G, h % G)``. With ``out``, the fold is one ``copy_``
    into it, casting to ``out``'s dtype on the way.
    """
    rows, hq, d = q.shape
    t = rows // bs
    g = hq // num_kv_heads
    src = q.view(bs, t, num_kv_heads, g, d).permute(0, 2, 1, 3, 4)
    if out is None:
        return src.reshape(bs, num_kv_heads * t * g, d)
    out.view(bs, num_kv_heads, t, g, d).copy_(src)
    return out


def unfold_block_output(
    of: torch.Tensor, o: torch.Tensor, num_kv_heads: int
) -> torch.Tensor:
    """Inverse of `fold_block_queries`, written into ``o`` ``[bs * T, HQ, D]``."""
    bs = of.shape[0]
    rows, hq, d = o.shape
    t = rows // bs
    g = hq // num_kv_heads
    o.view(bs, t, num_kv_heads, g, d).copy_(
        of.view(bs, num_kv_heads, t, g, d).permute(0, 2, 1, 3, 4)
    )
    return o


class DSparkGQABlockAttention:
    """aiter ``unified_attention`` (3D split-KV) on the folded draft block.

    Built once per deployment, for the pool it reads: ``num_kv_heads`` K and
    V heads per rank of ``head_size``, entries of ``block_size`` tokens,
    stored in ``kv_dtype``. The folded block comes with each call's q.
    """

    def __init__(
        self,
        device,
        max_bs: int,
        max_model_len: int,
        num_kv_heads: int,
        head_size: int,
        block_size: int,
        kv_dtype: torch.dtype,
        softmax_scale: float,
    ):
        self._ua = ua.unified_attention
        # What aiter picks its kernel and split config from. A heuristic, not a
        # bound: tiles come from each request's own `seqused_k`, which may run
        # T past it for a block anchored at the last position.
        self.max_model_len = max_model_len
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = block_size
        self.kv_dtype = kv_dtype
        self.softmax_scale = softmax_scale
        # Whether a read casts q to the pool's dtype.
        self.casts_q = kv_dtype.itemsize == 1 and gluon_takes_pool_dtype_q(
            head_size, block_size, kv_dtype
        )
        # q's descale when it is cast: the cast is a plain one, so 1.0.
        self._q_descale = torch.ones(1, dtype=torch.float32, device=device)
        # One query row per sequence, so `cu_seqlens_q` is a constant ramp,
        # sized for the engine's widest batch so a replay only slices it.
        self._cu_seqlens_q = torch.arange(max_bs + 1, dtype=torch.int32, device=device)

    def check_cache(self, k_cache, v_cache) -> None:
        """Refuse a pool other than the one this read was built for: the q cast
        was decided for its geometry and dtype, and the read takes both off the
        cache it is handed."""
        _check_pool(self, k_cache, v_cache)

    def __call__(
        self,
        q,  # [bs * T, HQ, D]; clamped in place when cast to fp8
        k_cache,  # [entries, E, HKV, D] FLASH layout
        v_cache,  # [entries, E, HKV, D]
        block_tables,  # [bs, W] entry ids
        kv_lens,  # [bs] keys each request attends, block rows included
        k_descale,  # [1] fp32, the pool's per-tensor scale
        v_descale,  # [1] fp32
    ) -> torch.Tensor:
        """Returns the block's attention output, ``[bs * T, HQ, D]`` in q's dtype."""
        bs = kv_lens.shape[0]
        hkv = k_cache.shape[2]
        quantized = self.casts_q
        if quantized:
            fp8_max = torch.finfo(k_cache.dtype).max
            q.clamp_(-fp8_max, fp8_max)
        rows, hq, d = q.shape
        qf = q.new_empty(
            (bs, hq * rows // bs, d), dtype=k_cache.dtype if quantized else q.dtype
        )
        fold_block_queries(q, bs, hkv, out=qf)
        of = q.new_empty(qf.shape)
        self._ua(
            q=qf,
            k=k_cache,
            v=v_cache,
            out=of,
            cu_seqlens_q=self._cu_seqlens_q[: bs + 1],
            max_seqlen_q=1,
            seqused_k=kv_lens,
            max_seqlen_k=self.max_model_len,
            softmax_scale=self.softmax_scale,
            causal=True,
            window_size=(-1, -1),
            block_table=block_tables,
            softcap=0,
            q_descale=self._q_descale if quantized else None,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        return unfold_block_output(of, q.new_empty(q.shape), hkv)


class DSparkGQAWindowBlockAttention:
    """aiter ``unified_attention`` on each block row as its own causal query
    over a ``window``-key sliding window of the draft's window ring.

    Built once per deployment like `DSparkGQABlockAttention`. `prepare_ring`,
    run outside any recording, writes the rows' ring page tables and key
    counts into buffers sized for ``max_bs`` requests of ``block_rows`` rows,
    which every call only slices, so a replay reads that step's rows. A row's
    table spans at most ``window_table_cols`` pages, so the key bound handed
    to aiter is that span whatever the context length. q is never cast: the
    draft attends in bf16 over a bf16 or fp8 ring.
    """

    def __init__(
        self,
        device,
        max_bs: int,
        num_kv_heads: int,
        block_rows: int,
        head_size: int,
        page_tokens: int,
        kv_dtype: torch.dtype,
        softmax_scale: float,
        window: int,
        ring_tokens: int = 0,
        num_heads: int = 0,
    ):
        self._ua = ua.unified_attention
        self.ring_tokens = ring_tokens
        self.num_heads = num_heads
        # `k31_tail.WindowRead` for this ring (``ATOM_K31_TAIL``), asked for when the ring
        # is bound; None: aiter's read.
        self._window_read = None
        self._asks_window_read = envs.ATOM_K31_TAIL and min(ring_tokens, num_heads) > 0
        self.window = window
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.block_size = page_tokens
        self.kv_dtype = kv_dtype
        self.softmax_scale = softmax_scale
        cols = window_table_cols(window, page_tokens)
        self.max_seqlen_k = cols * page_tokens
        rows = max_bs * block_rows
        self._cu_seqlens_q = torch.arange(rows + 1, dtype=torch.int32, device=device)
        # Page 0 and one key until the first `prepare_ring`: a read before it
        # stays inside the ring.
        self._row_tables = torch.zeros(rows, cols, dtype=torch.int32, device=device)
        self._row_lens = torch.ones(rows, dtype=torch.int32, device=device)
        self.block_rows = block_rows
        # (the tag store, weakly; `ring_block_launch`'s) for the ring this
        # read met last.
        self._ring_launch = (lambda: None, None)

    def check_cache(self, k_cache, v_cache) -> None:
        """Refuse a ring other than the one this read was built for."""
        _check_pool(self, k_cache, v_cache)
        if self._asks_window_read:
            from atom.model_ops.k31_tail import window_read

            self._asks_window_read = False
            self._window_read = window_read(
                k_cache,
                v_cache,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_size=self.head_size,
                block_rows=self.block_rows,
                window=self.window,
                page_tokens=self.block_size,
                ring_tokens=self.ring_tokens,
                kv_dtype=self.kv_dtype,
                softmax_scale=self.softmax_scale,
            )

    def prepare_ring(
        self,
        row_slots,  # [bs] each request's state slot, -1 for none
        anchors,  # [bs] each request's last context position
        block_positions,  # [bs, T]
        slots,  # [bs, T] out: the block rows' ring slots
        scheduled_bs: int,
        tags,  # [state slots, R] int32
        tag_store,  # tags' flat storage, one dump element past them
    ) -> None:
        """The block rows' ring slots, their tags cleared (a block row is not
        a context row), and each row's page table and key count, cut to what
        its request's ring holds (`ring_block_meta`, one launch)."""
        ring_block_meta(
            row_slots,
            anchors,
            block_positions,
            slots,
            scheduled_bs,
            tag_store,
            self._row_tables,
            self._row_lens,
            self._launch_constants(tags, tag_store),
        )

    def stage_ring(
        self,
        stage,
        vocab_max,
        row_slots,
        anchors,
        block_positions,
        ctx_lens,
        slots,
        scheduled_bs,
        tags,
        tag_store,
    ) -> None:
        """`prepare_ring` with the block's anchors, positions and context lengths written
        in the same launch (`k31_tail.draft.staged_ring_block`)."""
        from atom.model_ops.k31_tail.draft import staged_ring_block

        staged_ring_block(
            stage,
            vocab_max,
            row_slots,
            anchors,
            block_positions,
            ctx_lens,
            slots,
            scheduled_bs,
            tag_store,
            self._row_tables,
            self._row_lens,
            self._launch_constants(tags, tag_store),
        )

    def _launch_constants(self, tags, tag_store) -> dict:
        """`ring_block_launch`'s for this ring, made when the read first meets it."""
        bound, launch = self._ring_launch
        if bound() is not tag_store:
            launch = ring_block_launch(
                self.block_rows,
                tags,
                tag_store,
                self.window,
                self.block_size,
                self._row_tables,
                self._row_lens,
            )
            self._ring_launch = (weakref.ref(tag_store), launch)
        return launch

    def __call__(
        self,
        q,  # [bs * T, HQ, D] bf16, request-major
        k_cache,  # [pages, E, HKV, D] the ring's K plane
        v_cache,  # [pages, E, HKV, D] the ring's V plane
        k_descale,  # [1] fp32, the ring's per-tensor scale
        v_descale,  # [1] fp32
    ) -> torch.Tensor:
        """Returns the block's attention output, ``[bs * T, HQ, D]`` in q's dtype."""
        rows = q.shape[0]
        q = q.contiguous()
        if self._window_read is not None and self._window_read.serves(rows):
            return self._window_read(
                q,
                k_cache,
                v_cache,
                k_descale,
                v_descale,
                self._row_tables,
                self._row_lens,
            )
        out = q.new_empty(q.shape)
        self._ua(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=self._cu_seqlens_q[: rows + 1],
            max_seqlen_q=1,
            seqused_k=self._row_lens[:rows],
            max_seqlen_k=self.max_seqlen_k,
            softmax_scale=self.softmax_scale,
            causal=True,
            window_size=(self.window - 1, 0),
            block_table=self._row_tables[:rows],
            softcap=0,
            q_descale=None,
            k_descale=k_descale,
            v_descale=v_descale,
        )
        return out
