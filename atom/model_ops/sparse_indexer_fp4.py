# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""FP4 scoring for a DSA sparse indexer: the predicate and the ABI.

FP4 is a change of dtype, not a second cache: `indexer_qk_rope_quant_and_cache`
writes packed E2M1 keys plus their e8m0 scales in place of the FP8 row, and
`flydsl_pa_mqa_logits_fp4` scores them straight out of the paged cache.
Every number here is one those kernels fix, so it drifts with them.
The explicit OPUS layout instead uses ``dsa_fp4`` and the gfx950 MFMA layout;
it is not a view-compatible replacement for the legacy FP4 permutation.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import torch

from atom.model_ops.indexer.layout import MFMA, PRESHUFFLE

logger = logging.getLogger("atom")


# The fused writer's FP4 group width, against 128 on the FP8 path.
FP4_QUANT_BLOCK_SIZE = 32
# `pa_mqa_logits_fp4*` pack four N-tiles' e8m0 bytes into one dword and read
# them with N_PHYS == 1, which holds only where a paged block covers exactly
# NTPW(4) x MFMA_N(16) indexer rows.
FP4_KV_BLOCK_SIZE = 64
_MFMA_M = 16
_K_TILE = 128


def _gfx() -> str:
    """The chip this is running on, imported on use rather than at module scope:
    a non-GPU install carries `aiter` without `aiter.jit`, and the rest of this
    module is ABI constants such an install still has to be able to read."""
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime()


def sparse_indexer_fp4_enabled(
    index_cache_dtype: str | None, config: Any, *, warn: bool = False
) -> bool:
    """Does this layer's DSA indexer score in FP4? The one place that decides.

    Structural, never per-model: the kernels need an indexer whose head dim is a
    single 128-wide K tile and whose head count tiles by MFMA_M, on a chip that
    has them. That also reaches the right verdict for an MTP draft, whose
    `model_type` `SpeculativeConfig._MTP_TYPE_MAP` has rewritten but whose
    indexer geometry -- and cache, shared with the target -- is unchanged.

    The metadata builder and `Indexer.__init__` must agree: the builder picks the
    cache-pool width, but warmup traces the indexer's graph piece before
    `allocate_kv_cache` runs, so a layer that guessed wrong bakes in the other
    branch. Pass `warn=True` from the builder only; the Indexer runs per layer.
    """
    if index_cache_dtype != "fp4":
        return False
    head_dim = getattr(config, "index_head_dim", None)
    n_heads = getattr(config, "index_n_heads", None)
    if not getattr(config, "index_topk", None):
        why = "the layer has no sparse indexer"
    elif head_dim != _K_TILE:
        why = f"index_head_dim is {head_dim}, not {_K_TILE}"
    elif not n_heads or n_heads % _MFMA_M:
        why = f"index_n_heads is {n_heads}, not a multiple of {_MFMA_M}"
    elif (getattr(config, "index_kpool", 1) or 1) != 1:
        # A pooled indexer scores through `sparse_attn_indexer_kpool`, which has
        # no FP4 arm, and keeps `block_size // index_kpool` rows per block --
        # so it would also hand the scorer a block size the cache never used.
        why = f"index_kpool is {config.index_kpool}, and pooling has no FP4 scorer"
    elif (gfx := _gfx()) != "gfx950":
        why = f"{gfx} does not have the FP4 mqa-logits kernels"
    else:
        return True
    if warn:
        logger.warning("FP4 sparse indexer unavailable (%s); scoring in FP8.", why)
    return False


def assert_fp4_indexer_supported(
    *, packed_writer: bool, prefill_context_parallel: bool
) -> None:
    """Reject the FP4 requests this build cannot serve.

    Both are knobs the user set, not geometry we can read off the config, so
    they raise instead of falling back: quietly ignoring `--index-cache-dtype
    fp4` would hide which of the two cost the memory the flag was asked for.
    """
    if not packed_writer:
        raise ValueError(
            "The FP4 sparse indexer requires a packed Q/K cache writer. "
            "The preshuffle layout requires the fused QK/RoPE/cache kernel "
            "and ATOM_DISABLE_DS_INDEXER_QK_ROPE_CACHE_FUSION unset. "
            "Supported NoPE indexers require --index-cache-layout mfma. "
            "Otherwise pass --index-cache-dtype fp8."
        )
    if prefill_context_parallel:
        raise ValueError(
            "The FP4 sparse indexer does not support PCP, whose candidate "
            "exchange is the one reader of the fp32 `weights` the FP4 writer "
            "does not produce. Pass --index-cache-dtype fp8."
        )


def fp4_q_scale_shape(
    tokens: int, heads: int, head_dim: int, *, layout: str = PRESHUFFLE
) -> tuple:
    """`q_scale_out`'s shape: `[T, k_tiles, 4, 16, round_up(H // 16, 4)]`.

    In PRESHUFFLE, the trailing pad is the dword a lane loads its four
    M-tile scale bytes with, so it is four even where the head count needs two.
    MFMA uses the OPUS shape `[T, 2, 32, H // 16]` for D128 and H32/H64;
    its E8M0 addressing differs from the PRESHUFFLE permutation.
    """
    if layout == MFMA:
        if head_dim != 128 or heads not in (32, 64):
            raise ValueError("OPUS DSA FP4 requires H=32/64 and D=128")
        return (tokens, 2, 32, heads // 16)
    if layout != PRESHUFFLE:
        raise ValueError(f"Unsupported DSA FP4 layout: {layout}")
    m_tiles = heads // _MFMA_M
    return (tokens, head_dim // _K_TILE, 4, _MFMA_M, -(-m_tiles // 4) * 4)


def fp4_index_scale_rows(rows: torch.Tensor, block_size: int) -> torch.Tensor:
    """Where logical block rows `rows` sit on the e8m0 plane's row axis.

    `indexer_qk_rope_quant_and_cache` stores that axis as an `_MFMA_M`-wide
    transpose of the packed plane's, which is flat. Everything else addresses
    both planes by the same logical row, so any reader that moves the two
    together has to bend exactly here or it mixes exponents across a block --
    silently, since every index stays in bounds.

    `block_size` is the caller's own page size, taken rather than assumed: the
    lane count is a property of the plane the kernel wrote, and a caller paging
    the cache differently would otherwise get a wrong mapping that is still
    in-bounds. `fp4_index_block_shapes` is what holds the two equal.
    """
    if block_size != FP4_KV_BLOCK_SIZE:
        raise ValueError(
            f"the FP4 e8m0 row swizzle describes {FP4_KV_BLOCK_SIZE}-row blocks, "
            f"got {block_size}"
        )
    lanes = FP4_KV_BLOCK_SIZE // _MFMA_M
    return (rows % _MFMA_M) * lanes + rows // _MFMA_M


def fp4_index_block_shapes(
    rows: int, head_dim: int, *, layout: str = PRESHUFFLE
) -> tuple[tuple, tuple]:
    """One block's packed-E2M1 and e8m0 shapes, for one indexer layer."""
    if rows != FP4_KV_BLOCK_SIZE:
        raise ValueError(
            f"The FP4 sparse indexer requires --block-size {FP4_KV_BLOCK_SIZE}, "
            f"got {rows}"
        )
    k_tiles = head_dim // _K_TILE
    if layout == MFMA:
        if head_dim != 128:
            raise ValueError("OPUS DSA FP4 requires head_dim=128")
        return (4, rows, 16), (2, 32, 4)
    if layout != PRESHUFFLE:
        raise ValueError(f"Unsupported DSA FP4 layout: {layout}")
    return (k_tiles, 4, rows, 16), (k_tiles, 4, rows)


def fp4_index_row_byte_offsets(
    head_dim: int, *, layout: str = PRESHUFFLE
) -> tuple[torch.Tensor, torch.Tensor]:
    """Each block row's bytes within one block of the packed and e8m0 planes.

    Two `(FP4_KV_BLOCK_SIZE, bytes_per_row)` int64 tables, data then scale: row
    `r` of a block owns exactly the bytes at `table[r]` of that block's plane.
    A reader moving rows between blocks (the P/D DCP gather) applies the same
    table at both ends, so the order of a row's bytes is immaterial; which
    bytes are the row's is what each layout fixes -- the packed plane's row
    axis is flat, PRESHUFFLE's e8m0 one is `fp4_index_scale_rows`' transpose,
    and MFMA's both follow the OPUS byte maps.
    """
    from atom.model_ops.indexer.layout import fp4_cache_byte, fp4_scale_byte

    rows = torch.arange(FP4_KV_BLOCK_SIZE, dtype=torch.int64)
    data_shape, scale_shape = fp4_index_block_shapes(
        FP4_KV_BLOCK_SIZE, head_dim, layout=layout
    )
    if layout == MFMA:
        packed_cols = torch.arange(head_dim // 2, dtype=torch.int64)
        chunks = torch.arange(head_dim // FP4_QUANT_BLOCK_SIZE, dtype=torch.int64)
        return (
            fp4_cache_byte(rows[:, None], packed_cols[None, :]),
            fp4_scale_byte(rows[:, None], chunks[None, :]),
        )
    # PRESHUFFLE: data `(k_tiles, 4, rows, 16)`, scale `(k_tiles, 4, rows)`.
    data = torch.arange(math.prod(data_shape), dtype=torch.int64).view(data_shape)
    data = data.permute(2, 0, 1, 3).reshape(FP4_KV_BLOCK_SIZE, -1)
    scale = torch.arange(math.prod(scale_shape), dtype=torch.int64).view(scale_shape)
    scale = scale.permute(2, 0, 1).reshape(FP4_KV_BLOCK_SIZE, -1)
    return data, scale[fp4_index_scale_rows(rows, FP4_KV_BLOCK_SIZE)]
