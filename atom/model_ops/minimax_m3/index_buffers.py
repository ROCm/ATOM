# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors
"""The index scorers' persistent state (the FP4 (MXFP4 / NVFP4) record, the bf16 / FP8
prefill scores) and its allocation, in a module that imports no aiter or triton at the
top: the kernels' modules (`sparse_attn`, `index_topk`) import aiter, and
`aiter_attention`, which the CPU unit suite imports, allocates both through this
module."""

from dataclasses import dataclass, replace

import torch

from atom.config import FP4_CACHE_DTYPES
from atom.model_ops.minimax_m3.geometry import SPARSE_BLOCK_SIZE
from atom.model_ops.sparse_indexer_chunk import LogitsWorkspace


@dataclass(frozen=True)
class IndexScoreBuffers:
    """The FP4 (MXFP4 / NVFP4) index scorer's persistent state, one immutable record.

    ``scores`` is the `LogitsWorkspace` every layer's scorer writes its fp32 block
    scores into, viewed contiguous ``[heads, rows, width]`` (what aiter's selector
    needs); never filled, since the selectors read a row only up to its valid
    blocks. ``work_map`` is the decode scorer's dispatch map and ``max_block`` the
    block count it was built at: checked for an exact match, and fixed across graph
    replays. A prefill step's record has neither.

    Under indexer CP (``cp_world > 1``) the decode scorer runs every index head over
    this rank's blocks ``b % cp_world == cp_rank`` only: the map is that shard's and
    ``max_block`` its bound, ``ceil(blocks / cp_world)``. A prefill stays TP.
    """

    scores: LogitsWorkspace
    work_map: torch.Tensor | None = None
    max_block: int = 0
    nvfp4: bool = False  # the index cache is NVFP4 (else MXFP4)
    cp_world: int = 1
    cp_rank: int = 0

    @property
    def shard(self) -> dict:
        """The CP shard as aiter's work map and scorer take it."""
        return _shard(self.cp_world, self.cp_rank)


def _shard(cp_world: int, cp_rank: int) -> dict:
    # nothing unsharded, so that launch keeps the exact call it has without CP
    if cp_world == 1:
        return {}
    return {"cp_world": cp_world, "cp_rank": cp_rank}


def allocate_prefill_scores(
    config, device, *, index_scorers: dict[str, IndexScoreBuffers], num_idx_heads: int
) -> LogitsWorkspace | None:
    """The workspace a prefill's block scores of a bf16 / FP8 index cache are written
    to; None when an FP4 record (``"" in index_scorers``) holds its own, and in
    RapidServe's decode process, which runs no prefill.

    As large as the widest prefill step: ``num_idx_heads * max_num_batched_tokens`` rows
    over the model length's blocks. A tensor per layer call would follow the longest
    context of the step, and each new longest one would add a segment to the caching
    allocator that no later, longer one fits in. The memory profile does not show such
    tensors: its warmup is a dummy run, which skips the attention. Shared by every layer,
    as the FP4 record's workspace, and allocated in the builder's constructor, so the
    memory profile counts it.
    """
    if "" in index_scorers or config.disagg_is_decode:
        return None
    max_block = -(-config.max_model_len // SPARSE_BLOCK_SIZE)
    return LogitsWorkspace(
        num_idx_heads * config.max_num_batched_tokens * max_block, device
    )


def allocate_index_scorers(
    config,
    device,
    *,
    max_bs: int,
    max_qlen: int,
    num_idx_heads: int,
    cp: tuple[int, int] = (1, 0),
) -> dict[str, IndexScoreBuffers]:
    """The builder's records by ubatch prefix (``""`` the whole step, ``ub<i>_`` a decode
    micro-batch); empty unless the index cache is MXFP4 or NVFP4, so ``"" in`` the result is the
    switch for "this model runs the FP4 index scorer".

    The scorer's grid is its work map's row count, so the block bound is the model
    length's and the map buffer is capacity (the exact grid is not monotonic in the
    batch). Every layer shares one `LogitsWorkspace` for the scores (a layer's scorer
    and selector run back to back on one stream), as wide as the map and tall enough
    for a decode step's rows or a prefill chunk's. Allocated in the builder's
    constructor, so the memory profile counts it.

    A decode TBO also gets a map per ubatch (both ubatches' metadata are alive at once)
    but shares the step's scores: both run on one compute stream and a layer's scorer
    and selector sit in one `index_topk` call. A ubatch is one token a request, so
    q == 1 for its map; `cut_decode_ubatches` cuts ``max_bs`` requests at
    ``max_bs // 2``.

    ``cp`` is this rank's indexer-CP ``(world, rank)``: the decode map and bound are
    the shard's, over ``num_idx_heads * world`` heads, and the workspace fits that
    too. A prefill chunk still scores ``num_idx_heads`` heads over every block.
    """
    if config.index_cache_dtype not in FP4_CACHE_DTYPES:
        return {}
    # once, at construction: this module must stay importable without aiter
    from aiter.ops.flydsl import minimax_m3_index_score_work_map_capacity

    cp_world, cp_rank = cp
    max_block = -(-config.max_model_len // SPARSE_BLOCK_SIZE)
    decode_heads = num_idx_heads * cp_world
    decode_block = -(-max_block // cp_world)

    def work_map(batch: int, query_len: int) -> torch.Tensor:
        # allocated once: a captured graph bakes its pointer
        rows = 0
        if batch > 0:
            rows = minimax_m3_index_score_work_map_capacity(
                batch,
                decode_block,
                query_len,
                decode_heads,
                **_shard(cp_world, cp_rank),
            )
        return torch.empty((rows, 2), dtype=torch.int32, device=device)

    rows = max(max_bs * max_qlen, config.max_num_batched_tokens)
    capacity = max(
        num_idx_heads * rows * max_block,
        decode_heads * max_bs * max_qlen * decode_block,
    )
    scorers = {
        "": IndexScoreBuffers(
            scores=LogitsWorkspace(capacity, device),
            work_map=work_map(max_bs, max_qlen),
            max_block=decode_block,
            nvfp4=config.index_cache_dtype == "nvfp4",
            cp_world=cp_world,
            cp_rank=cp_rank,
        )
    }
    if config.enable_tbo and config.enable_tbo_decode:
        first = max_bs // 2
        for i, batch in enumerate((first, max_bs - first)):
            scorers[f"ub{i}_"] = replace(scorers[""], work_map=work_map(batch, 1))
    return scorers
