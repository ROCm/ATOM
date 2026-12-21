# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Row-parallel DSA prefill under DCP (``ATOM_DSA_ROW_PARALLEL_PREFILL``).

Under DCP a sparse prefill either replicates its query side (the "q"
transport: every rank attends every row with the group's heads over the
1/dcp of each row's top-k it holds, and the group merges the partials by
LSE) or moves the KV (the "kv" transport, `dcp_ops`: every rank attends
every row with its own heads over the whole top-k of the step's gathered
KV). Row-parallel splits the rows instead, contiguously as the indexer
already does (``RowSplit.of``: rank r takes ``[r * ceil(T / dcp), ...)``).
Each rank

  1. scores its rows only and maps their whole top-k to rows of the gathered
     KV (no candidate exchange, no ownership filter);
  2. writes every new token's KV at the slots it owns, as the "q" transport
     does, and projects and absorbs its rows' queries for all the group's
     heads (QREP's q_proj);
  3. all-gathers the step's KV rows, as the "kv" transport does
     (`dcp_sparse_prefill_kv_plan`, `dcp_gather_sparse_prefill_kv`);
  4. attends its rows over their whole top-k: no LSE, nothing to merge;
  5. projects V for its rows (all heads) and hands each rank its heads of
     every row back in one bf16 all-to-all -- the layout the "q" transport's
     merge leaves for o_proj.

A rank's attention work item is a row with all the group's heads, so a rank
runs 1/dcp of the rows' items instead of all of them (the "kv" transport's
items are every row with a rank's few heads).

Numerics: a row's softmax runs over its whole top-k in one kernel call, as
without DCP and as the "kv" transport does, instead of the "q" transport's
dcp LSE-merged partials. The KV codes, the fp8 query and the bf16 V
projection are the "q" transport's.
"""

import logging
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

logger = logging.getLogger("atom")

ENV = "ATOM_DSA_ROW_PARALLEL_PREFILL"

# Steps of fewer new tokens keep the default path (Kimi-K3.1 was measured
# from here up). A step a prefill token graph holds keeps it too: the
# recording runs the default path (`_dsa_row_parallel_step`).
MIN_TOKENS = 4096


def builder_blocker(
    *,
    is_sparse: bool,
    dcp_world_size: int,
    kv_cache_dtype: str,
    mla_page_size: int,
    indexer_fp4: bool,
    index_kpool: int,
    persistent_plan: bool,
) -> str | None:
    """Why a metadata builder cannot plan row-parallel steps, or None.

    The gathered KV is the "kv" transport's (fp8 cache rows read at page size
    1; no plugin, no PCP: `dcp_sparse_prefill_kv_blocker`); the indexer's rows
    must be FP4 paged rows, which score each row against the whole key set in
    one pass; the plan goes into the persistent sparse-prefill work buffers.
    """
    from atom.model_ops.dcp_ops import dcp_sparse_prefill_kv_blocker

    if not is_sparse:
        return "no sparse (DSA) attention"
    if dcp_world_size <= 1:
        return "DCP is off"
    if not indexer_fp4:
        return "a non-FP4 indexer"
    if index_kpool > 1:
        return "a pooled indexer"
    if not persistent_plan:
        return "no persistent DCP sparse prefill plan"
    return dcp_sparse_prefill_kv_blocker(kv_cache_dtype, mla_page_size)


@dataclass
class DsaRowParallel:
    """A row-parallel prefill step, built by the metadata builder: this
    rank's rows ``[first, end)`` of ``num_tokens``, ``stride`` rows a rank
    (``RowSplit.of``), the gathered KV's layout (``kv``, a
    `DcpSparsePrefillKV`), and the attention's arguments over this rank's
    rows. ``kv_indptr`` is the rows' ``sparse_kv_indptr`` rebased to 0; their
    candidates start at ``kv_base`` of ``sparse_kv_indices``."""

    num_tokens: int
    first: int
    end: int
    stride: int
    kv: object  # dcp_ops.DcpSparsePrefillKV
    kv_base: int
    kv_indptr: torch.Tensor  # int32 [end - first + 1]
    cu_seqlens_q: torch.Tensor  # int32 [end - first + 1]
    last_page_lens: torch.Tensor  # int32 [end - first]
    no_slots: torch.Tensor  # int64 [end - first], all -1
    work: Mapping[str, torch.Tensor]

    @property
    def rows(self) -> int:
        return self.end - self.first


def own_kv_indptr(
    host_indptr: np.ndarray, first: int, end: int
) -> tuple[np.ndarray, int]:
    """Rows ``[first, end)``'s slice of the step's host ``sparse_kv_indptr``,
    rebased to 0, and the offset it was rebased by."""
    own = host_indptr[first : end + 1].astype(np.int64)
    base = int(own[0])
    return (own - base).astype(np.int32), base


def rows_to_heads(projected: torch.Tensor, num_rows: int, cp_group) -> torch.Tensor:
    """Each rank's rows of all heads to every row of this rank's heads.

    ``projected``: ``[world * h, stride, v]`` head-major, this rank's
    ``stride`` rows. Returns ``[num_rows, h * v]``, rows in order: rank r's
    rows are rows ``[r * stride, (r + 1) * stride)``. Rows past the step's
    tokens -- a rank's tail, or the layer input's padding -- are not
    defined."""
    world = cp_group.world_size
    heads, stride, v = projected.shape
    send = projected.view(world, heads // world, stride, v)
    recv = torch.empty_like(send)
    torch.distributed.all_to_all_single(recv, send, group=cp_group.device_group)
    out = recv.permute(0, 2, 1, 3).reshape(world * stride, -1)
    if out.shape[0] >= num_rows:
        return out[:num_rows]
    return torch.nn.functional.pad(out, (0, 0, 0, num_rows - out.shape[0]))


def scratch_bytes(
    max_kv_rows: int,
    world: int,
    tokens: int,
    *,
    group_heads: int,
    kernel_heads: int,
    kv_lora_rank: int,
    rope_dim: int,
    v_head_dim: int,
) -> int:
    """What a row-parallel step of ``tokens`` new tokens adds in one layer, for
    the memory profile, whose dummy run attends nothing: the fp8 gathered KV
    at the cap and this rank's share of it, then over this rank's rows the
    fp8 query (and its kernel-width copy), the bf16 output, the projected V
    sent and received, and every row of this rank's heads."""
    d = kv_lora_rank + rope_dim
    rows = -(-tokens // world)
    query = rows * group_heads * d + (
        rows * kernel_heads * d if kernel_heads > group_heads else 0
    )
    return (
        (max_kv_rows + -(-max_kv_rows // world)) * d
        + query
        + rows * kernel_heads * kv_lora_rank * 2
        + 2 * rows * group_heads * v_head_dim * 2
        + tokens * (group_heads // world) * v_head_dim * 2
    )
