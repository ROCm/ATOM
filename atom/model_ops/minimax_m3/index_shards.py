# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3.1 DCP: the indexer key cache sharded over the TP ranks, a 128-token
block per owner.

At TP == num_key_value_heads (M3.1 at TP4) a rank holds one KV head, so its K/V
pages are already a disjoint shard of the node's: nothing of them is replicated,
and splitting their tokens over ranks would move bytes without freeing any. The
one cache every rank holds in full is the indexer's key (one 128-wide key a token,
read by every index head): 72 of a rank's 216 bytes a token and layer under the
gfx1250 stack. ``--decode-context-parallel-size N`` therefore shards that cache
and nothing else (``Config.index_cache_shards``, see ``minimax_m3.config``):

- a scheduler block spans N sparse blocks (``kv_cache_block_size`` becomes
  ``128 * N``), so a block-table entry ``e`` expands to the page-128 ids
  ``e * N + j`` (``block_table_convert_triton``), exactly as any
  ``--block-size`` above 128 does;
- every rank keeps the K/V of its own head for all ``128 * N`` tokens of an
  entry, and the index key of the entry's sub-block ``j`` only on rank ``j``:
  logical block ``b`` is rank ``b % N``'s, the very blocks the indexer-CP
  scorer already gives that rank (``indexer_context_parallel._context_score``:
  ``block = local * WORLD + RANK``). An entry carries 128 index rows instead of
  ``128 * N``.

Addressing on a rank ``r``:

- the index page of page-128 id ``p`` is ``p // N`` (its entry); only
  ``p % N == r`` is stored here (`index_block_table`);
- a token's index slot is that page's row, -1 where another rank owns the block
  (`index_slot_mapping`); every index writer skips a -1 slot.

A decode step needs nothing more: its CP scorer reads only the blocks this rank
owns. A prefill scores every block of its requests with this rank's own index
head (the TP scorer, causal-tiled over ragged chunks), so it gathers the owners'
pages of its requests into one transient replica first (`IndexGatherPlan`,
`gather_index_pages`): every rank packs the pages it owns, an all-gather lands
them, and a table addresses the gathered pages in place.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

# Rows of one page of the index cache: one sparse block.
INDEX_PAGE_ROWS = 128
# The v4g_fp4 index row: an e2m1 payload of 128 / 2 bytes and an E4M3 scale per
# 16 elements, 128 / 16 bytes (`index_fp4.fp4_index_row_bytes(128)`).
INDEX_PAYLOAD_ROW_BYTES = 64
INDEX_SCALE_ROW_BYTES = 8


def index_slot_mapping(
    slot_mapping: torch.Tensor,
    shards: int,
    rank: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Each token's slot in this rank's sharded index cache, -1 where it is not
    stored here.

    ``slot_mapping`` is the K/V slot over page-128 ids (``p * 128 + row``, -1 for
    a token written nowhere). Page ``p`` is owned by rank ``p % shards`` and kept
    there as index page ``p // shards``. A pure function of the K/V slot, so it
    holds for every step shape (decode rows, prefill chunks, pad rows) alike.
    """
    if shards < 1 or not 0 <= rank < shards:
        raise ValueError(f"index shard {rank} of {shards}")
    page = torch.div(slot_mapping, INDEX_PAGE_ROWS, rounding_mode="floor")
    row = slot_mapping - page * INDEX_PAGE_ROWS
    owned = (slot_mapping >= 0) & (torch.remainder(page, shards) == rank)
    local = torch.div(page, shards, rounding_mode="floor") * INDEX_PAGE_ROWS + row
    result = torch.where(owned, local, torch.full_like(slot_mapping, -1))
    if out is None:
        return result
    out[: result.shape[0]].copy_(result)
    return out[: result.shape[0]]


def index_write_slots(metadata) -> torch.Tensor:
    """The slots the index-key writers take: a sharded index cache's own
    (`MiniMaxM3SparseMetadata.index_slot_mapping`), else the K/V slots. Takes any
    metadata with a ``slot_mapping`` (a step without sparse metadata hands its
    attention metadata)."""
    slots = getattr(metadata, "index_slot_mapping", None)
    return metadata.slot_mapping if slots is None else slots


def index_block_table(
    page_table: torch.Tensor,
    shards: int,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """The index page of each page-128 id: its entry, ``p // shards``.

    Read only at the blocks the reading rank owns (``block % shards == rank``,
    whose page-128 id has the same residue): the CP decode scorer reads exactly
    those. A -1 stays -1 (floor division), and an unallocated column's 0 stays 0.
    """
    result = torch.div(page_table, shards, rounding_mode="floor")
    if out is None:
        return result
    view = out[: result.shape[0], : result.shape[1]]
    view.copy_(result)
    return view


@dataclass(frozen=True)
class IndexGatherPlan:
    """What a prefill step gathers of the sharded index, the same for every layer.

    ``pack``: this rank's owned index pages of the step's requests, in the order
    the all-gather lands them (``rows`` of them, padded with page 0, never read);
    ``table``: ``[requests, max_blocks]`` int32, each logical block's page in the
    gathered ``[shards * rows]`` replica (owner ``j``'s pages are rows
    ``j * rows ...``); ``rows``: pages a rank contributes (the largest owner's).
    """

    pack: torch.Tensor
    table: torch.Tensor
    rows: int
    shards: int


def index_gather_layout(
    entry_tables: np.ndarray,
    seq_lens: np.ndarray,
    shards: int,
) -> tuple[list[np.ndarray], np.ndarray, int]:
    """Host arithmetic of `IndexGatherPlan`, for every rank at once.

    ``entry_tables`` is the scheduler's ``[requests, >= ceil(max_blocks /
    shards)]`` block table (one entry a ``128 * shards`` tokens), ``seq_lens``
    each request's keys (cached + new). Logical block ``b`` of request ``i`` is
    owner ``b % shards``'s index page ``entry_tables[i, b // shards]``. Returns
    each owner's packed index pages, the gathered table, and the rows a rank
    contributes. Pure numpy, so the layout every rank builds is the same by
    construction.
    """
    seq_lens = np.asarray(seq_lens, dtype=np.int64)
    blocks = -(-seq_lens // INDEX_PAGE_ROWS)
    width = int(blocks.max(initial=0))
    if entry_tables.shape[1] * shards < width:
        raise ValueError(
            f"block table holds {entry_tables.shape[1]} entries of {shards} blocks, "
            f"a request has {width} blocks"
        )
    req = np.repeat(np.arange(len(seq_lens)), blocks)
    blk = np.arange(int(blocks.sum())) - np.repeat(np.cumsum(blocks) - blocks, blocks)
    owner = blk % shards
    pages = entry_tables[req, blk // shards].astype(np.int64)
    packs, pos = [], np.empty_like(blk)
    for j in range(shards):
        mine = owner == j
        packs.append(pages[mine])
        pos[mine] = np.arange(int(mine.sum()))
    rows = max(1, max(len(p) for p in packs))
    table = np.zeros((len(seq_lens), max(1, width)), dtype=np.int32)
    table[req, blk] = owner * rows + pos
    return packs, table, rows


def make_index_gather_plan(
    entry_tables: np.ndarray,
    seq_lens: np.ndarray,
    shards: int,
    rank: int,
    device,
) -> IndexGatherPlan:
    """This rank's `IndexGatherPlan` for a prefill step (built once, read by
    every sparse layer of the step)."""
    packs, table, rows = index_gather_layout(entry_tables, seq_lens, shards)
    pack = np.zeros(rows, dtype=np.int64)
    pack[: len(packs[rank])] = packs[rank]
    return IndexGatherPlan(
        pack=torch.from_numpy(pack).to(device, non_blocking=True),
        table=torch.from_numpy(table).to(device, non_blocking=True),
        rows=rows,
        shards=shards,
    )


def pack_index_pages(
    payload: torch.Tensor,  # [pages, 128, 64] uint8, this rank's shard
    scale: torch.Tensor,  # [pages, 128, 8] uint8
    pack: torch.Tensor,  # [rows] int64 index pages
) -> torch.Tensor:
    """This rank's owned pages of a step as ``[rows, 128 * 72]`` bytes: a page's
    payload rows, then its scale rows, the unit `gathered_index_views` reads."""
    rows = pack.shape[0]
    page_payload = INDEX_PAGE_ROWS * INDEX_PAYLOAD_ROW_BYTES
    page_scale = INDEX_PAGE_ROWS * INDEX_SCALE_ROW_BYTES
    out = torch.empty(
        (rows, page_payload + page_scale), dtype=torch.uint8, device=payload.device
    )
    out[:, :page_payload].copy_(payload.index_select(0, pack).reshape(rows, -1))
    out[:, page_payload:].copy_(scale.index_select(0, pack).reshape(rows, -1))
    return out


def gathered_index_views(gathered: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The FP4 index planes the scorers read (`index_topk._check_fp4_index`:
    contiguous rows, 16 B aligned pages) over a ``[pages, 128 * 72]`` gather."""
    page_payload = INDEX_PAGE_ROWS * INDEX_PAYLOAD_ROW_BYTES
    pages = gathered.shape[0]
    payload = gathered[:, :page_payload].view(
        pages, INDEX_PAGE_ROWS, INDEX_PAYLOAD_ROW_BYTES
    )
    scale = gathered[:, page_payload:].view(
        pages, INDEX_PAGE_ROWS, INDEX_SCALE_ROW_BYTES
    )
    return payload, scale


def gather_index_pages(
    payload: torch.Tensor,
    scale: torch.Tensor,
    plan: IndexGatherPlan,
    device_group,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One layer's index pages of a prefill step, every owner's, in one
    all-gather over the shard group (the TP group: rank ``j`` owns sub-block
    ``j``, so the group's rank order is the owners' order `plan.table` assumes).
    Returns the gathered payload and scale planes, addressed by ``plan.table``."""
    local = pack_index_pages(payload, scale, plan.pack)
    gathered = torch.empty(
        (plan.shards * plan.rows, local.shape[1]),
        dtype=torch.uint8,
        device=local.device,
    )
    torch.distributed.all_gather_into_tensor(gathered, local, group=device_group)
    return gathered_index_views(gathered)
