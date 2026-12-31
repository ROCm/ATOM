# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""NVFP4 page geometry of MiniMax-M3's sparse KV and index caches
(``--kv-cache-dtype nvfp4`` / ``--index-cache-dtype nvfp4``).

NVFP4 here is e2m1 data with one e4m3 scale per 16 elements, and (K, V only) one
fp32 *global* scale per layer that lives outside the page. A page is one buffer
holding data and scales, 128 tokens of head_dim 128. The K/V pool of
``ATOM_M3_SPARSE_KV_NVFP4`` is another layout, with neither: :class:`TokenNvfp4Layout`.

Index page, one per block (9216 B)::

    [128 tokens x 64 B e2m1 data][128 tokens x 8 B e4m3 scales]

token-major, the low nibble the even element; what aiter reads as the two views of
:func:`index_page_views`: ``score_flydsl_nvfp4`` / ``score_prefill_flydsl_nvfp4`` on
gfx950, and on gfx1250, beside that K/V pool, ``index_topk_decode_nvfp4`` /
``index_score_prefill_nvfp4``.

KV page, one per block, all kv heads of K then all of V (``2 * Hkv * 9216`` B)::

    [K: Hkv x 8192 B data | Hkv x 1024 B scales][V: same]

K scales and V data / scales are in the order the sparse-PA kernel's MFMA lanes
want them. aiter owns this layout (the writer, ``fused_qknorm_idxrqknorm`` in its NVFP4
mode, and the readers ``sparse_pa_nvfp4_{decode,prefill}``); the offsets
below are what the tests' independent reader uses, and the sizes are what the pool and
the index cache allocate.
"""

from dataclasses import dataclass

import torch

from atom.model_ops.attentions.pool_layout.entry_arena import EntryField
from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE

HEAD_DIM = 128
GROUP = 16  # elements one e4m3 scale covers
GROUPS = HEAD_DIM // GROUP
DATA_BYTES = HEAD_DIM // 2  # per token
SCALE_BYTES = GROUPS  # per token, index page
INDEX_DATA_PAGE_BYTES = SPARSE_BLOCK_SIZE * DATA_BYTES
INDEX_PAGE_BYTES = SPARSE_BLOCK_SIZE * (DATA_BYTES + SCALE_BYTES)  # 9216
HEAD_DATA_BYTES = SPARSE_BLOCK_SIZE * DATA_BYTES  # one head of one side, 8192
HEAD_SCALE_BYTES = SPARSE_BLOCK_SIZE * SCALE_BYTES  # 1024
HEAD_SIDE_BYTES = HEAD_DATA_BYTES + HEAD_SCALE_BYTES  # 9216 == INDEX_PAGE_BYTES


def kv_page_bytes(num_kv_heads: int) -> int:
    """Bytes of one KV page: K and V of every kv head."""
    return 2 * num_kv_heads * HEAD_SIDE_BYTES


def index_page_views(pages: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """(data, scale) views of uint8 index pages ``[..., INDEX_PAGE_BYTES]``.

    data ``[..., 128, 64]`` and scale ``[..., 128, 8]`` keep the leading dims and
    their strides: the two tensors ``score_flydsl_nvfp4`` takes, each with its
    own page stride.
    """
    if pages.dtype != torch.uint8 or pages.shape[-1] != INDEX_PAGE_BYTES:
        raise ValueError(
            f"NVFP4 index pages are uint8 [..., {INDEX_PAGE_BYTES}], got "
            f"{pages.dtype} {tuple(pages.shape)}"
        )
    if pages.stride(-1) != 1:
        raise ValueError("NVFP4 pages need a contiguous byte axis")
    lead, lead_strides = tuple(pages.shape[:-1]), tuple(pages.stride()[:-1])
    off = pages.storage_offset()
    data = pages.as_strided(
        (*lead, SPARSE_BLOCK_SIZE, DATA_BYTES), (*lead_strides, DATA_BYTES, 1), off
    )
    scale = pages.as_strided(
        (*lead, SPARSE_BLOCK_SIZE, SCALE_BYTES),
        (*lead_strides, SCALE_BYTES, 1),
        off + INDEX_DATA_PAGE_BYTES,
    )
    return data, scale


# Byte offsets inside one head's region of a KV page side, token t of the page,
# element d (scale group g = d // 16). r = t % 32, n = 4 * (r // 8) + r % 4.
#   K data   t * 64 + d // 2                  (low nibble: even d)
#   K scale  ((((t // 32) * 4 + g // 2) * 16 + n) * 2 + (r % 8) // 4) * 2 + g % 2
#   V data   ((t // 8) * 128 + d) * 4 + (t % 8) // 2   (nibble t % 2)
#   V scale  g * 128 + t
# plus, per head h of side s (0 = K, 1 = V): data region s * Hkv * 9216 + h * 8192,
# scale region s * Hkv * 9216 + Hkv * 8192 + h * 1024.
def head_regions(side: int, head: int, num_kv_heads: int) -> tuple[int, int]:
    """Page byte offsets of one head's data and scale regions of side 0 (K) / 1 (V)."""
    base = side * num_kv_heads * HEAD_SIDE_BYTES
    return (
        base + head * HEAD_DATA_BYTES,
        base + num_kv_heads * HEAD_DATA_BYTES + head * HEAD_SCALE_BYTES,
    )


@dataclass(frozen=True)
class Nvfp4KvLayout:
    """MiniMax-M3's sparse layers' K/V under ``--kv-cache-dtype nvfp4``, as an
    ``MhaKvPool`` layout: per page ONE field of ``2 * Hkv * 9216`` B holding K and V
    (the sparse-PA kernels address both sides off one page stride), no scale planes.
    ``kv_views`` returns that field twice, as (k, v): both name the same pages."""

    tag: str = "nvfp4"

    def check(self, block_size: int, head_dim: int, blocks_per_entry: int) -> None:
        if (
            block_size != SPARSE_BLOCK_SIZE
            or head_dim != HEAD_DIM
            or blocks_per_entry != 1
        ):
            raise ValueError(
                f"an NVFP4 KV page is {SPARSE_BLOCK_SIZE} tokens of head_dim {HEAD_DIM}, "
                f"one block an entry; got block_size {block_size}, head_dim "
                f"{head_dim}, {blocks_per_entry} blocks an entry"
            )

    def cache_fields(self, layers, entry_tokens, num_kv_heads, head_dim):
        return [EntryField("kv", layers, (kv_page_bytes(num_kv_heads),), torch.uint8)]

    def scale_fields(self, layers, entry_tokens, num_kv_heads):
        return []

    def kv_views(self, pool, layer):
        pages = pool.field_view(
            "kv", layer, torch.uint8, (-1, kv_page_bytes(pool.num_kv_heads))
        )
        return pages, pages

    def unit_format(self, pool, field):
        return pool.head_dim, pool.kv_dtype

    def head_runs(self, field: str, num_kv_heads: int) -> tuple[int, tuple[int, ...]]:
        """The page's head-major runs for a P/D head cut: K data, K scales, V data,
        V scales, each `num_kv_heads` heads of one width."""
        if field != "kv":
            raise ValueError(f"an NVFP4 KV pool has no field {field!r}")
        return (num_kv_heads, (HEAD_DATA_BYTES, HEAD_SCALE_BYTES) * 2)

    def bind(self, module, pool, config):
        pass


@dataclass(frozen=True)
class TokenNvfp4Layout:
    """MiniMax-M3's sparse layers' K/V under ``ATOM_M3_SPARSE_KV_NVFP4`` (gfx1250), as an
    ``MhaKvPool`` layout: K, V and their scales a field each, per page and kv head 128
    token rows of 64 B e2m1 data or of 8 B e4m3 scales, what aiter's FlyDSL paged decode
    reads. Not the one-buffer page of ``Nvfp4KvLayout``."""

    tag: str = "nvfp4"

    def check(self, block_size: int, head_dim: int, blocks_per_entry: int) -> None:
        Nvfp4KvLayout().check(block_size, head_dim, blocks_per_entry)

    def cache_fields(self, layers, entry_tokens, num_kv_heads, head_dim):
        per_entry = num_kv_heads * HEAD_DATA_BYTES
        return [
            EntryField("k", layers, (per_entry,), torch.uint8),
            EntryField("v", layers, (per_entry,), torch.uint8),
        ]

    def scale_fields(self, layers, entry_tokens, num_kv_heads):
        per_entry = num_kv_heads * HEAD_SCALE_BYTES
        return [
            EntryField("k_scale", layers, (per_entry,), torch.uint8),
            EntryField("v_scale", layers, (per_entry,), torch.uint8),
        ]

    def kv_views(self, pool, layer):
        shape = (-1, pool.num_kv_heads, SPARSE_BLOCK_SIZE, DATA_BYTES)
        return (
            pool.field_view("k", layer, torch.uint8, shape),
            pool.field_view("v", layer, torch.uint8, shape),
        )

    def scale_views(self, pool, layer):
        shape = (-1, pool.num_kv_heads, SPARSE_BLOCK_SIZE, SCALE_BYTES)
        return (
            pool.field_view("k_scale", layer, torch.uint8, shape),
            pool.field_view("v_scale", layer, torch.uint8, shape),
        )

    def unit_format(self, pool, field):
        if field in ("k_scale", "v_scale"):
            return GROUPS, "e4m3"
        return HEAD_DIM, "nvfp4"

    def head_runs(self, field: str, num_kv_heads: int) -> tuple[int, tuple[int, ...]]:
        """One head-major run a field: the writer and the reader view 128-token pages."""
        scales = field in ("k_scale", "v_scale")
        return num_kv_heads, (HEAD_SCALE_BYTES if scales else HEAD_DATA_BYTES,)

    def bind(self, module, pool, config):
        """Where a step's K/V wait, in the model dtype, for the pool's store: token-major
        ``[rows // 128, 2, 128, Hkv, D]`` and the identity slot mapping beside it. One for
        every sparse layer, since each quantizes its rows out before the next one writes.
        It holds the largest step a forward can run, ``max_num_batched_tokens`` rows:
        prefill chunks, decode steps and warmup are scheduled under it, and CUDA graph
        capture drops the decode buckets above it. The keys of an NVFP4 index wait
        beside them, ``[rows // 128, 128, D]``.

        The pool must hold that step too: AITER's page-128 writer checks the index cache,
        which has the pool's pages, against the K/V pages it is given."""
        if pool.layout_state is None:
            pages = -(-int(config.max_num_batched_tokens) // SPARSE_BLOCK_SIZE)
            if pool.entries < pages:
                raise ValueError(
                    "ATOM_M3_SPARSE_KV_NVFP4 needs the KV pool to hold one full step: "
                    f"{pool.entries} pages < {pages} staging pages. Lower "
                    "--max-num-batched-tokens / --max-num-seqs, or give the KV cache "
                    "more memory."
                )
            shape = (pages, 2, SPARSE_BLOCK_SIZE, pool.num_kv_heads, pool.head_dim)
            device = module.k_cache.device
            stage = torch.zeros(shape, dtype=config.torch_dtype, device=device)
            slots = torch.arange(pages * SPARSE_BLOCK_SIZE, device=device)
            index_stage = None
            if module.impl.pool_index:
                index_stage = stage.new_zeros((pages, SPARSE_BLOCK_SIZE, HEAD_DIM))
            pool.layout_state = (stage, slots, index_stage)
        impl = module.impl
        impl.kv_stage, impl.kv_stage_slots, impl.index_stage = pool.layout_state


# The one the sparse layers carry as ``kv_layout``: ``is`` tells them apart from every
# other cache.
TOKEN_NVFP4 = TokenNvfp4Layout()
