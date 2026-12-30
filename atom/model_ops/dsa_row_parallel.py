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

With ``ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT`` the front of the layer runs on
this rank's rows too (``torch.ops.aiter.kimi_k3_dsa_front``): ``fused_qkv_a``,
the q/kv norms and the indexer's ``wq_b``. Only the index keys are projected
for every row: the indexer caches them at the slots this rank owns, which lie
in every rank's rows. The new tokens' KV then comes from their own ranks: step
2 writes this rank's rows' codes after its shard of the gathered KV
(``block_rows`` = shard rows + ``new_stride``), step 3 gathers both at once,
and each rank copies its owned slots out of the gathered rows
(``write_new_kv``).

Numerics: a row's softmax runs over its whole top-k in one kernel call, as
without DCP and as the "kv" transport does, instead of the "q" transport's
dcp LSE-merged partials. The KV codes, the fp8 query and the bf16 V
projection are the "q" transport's. With the front, its GEMMs see this
rank's rows, or the index-key columns, only, so a kernel may sum in another
order.
"""

import logging
import weakref
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np
import torch
import triton
import triton.language as tl

from atom.utils import upload_numpy

if TYPE_CHECKING:
    from atom.model_ops.dcp_ops import DcpSparsePrefillKV
    from atom.model_ops.indexer.rows import RowSplit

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
    is_indexer_fp4: bool,
    index_kpool: int,
    has_persistent_plan: bool,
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
    if not is_indexer_fp4:
        return "a non-FP4 indexer"
    if index_kpool > 1:
        return "a pooled indexer"
    if not has_persistent_plan:
        return "no persistent DCP sparse prefill plan"
    return dcp_sparse_prefill_kv_blocker(kv_cache_dtype, mla_page_size)


# The layers that opted in and the ones the builder turned on. Kept here, not
# on the layer, so the shared MLAAttention carries no state for this path.
_opted_in = weakref.WeakSet()
_turned_on = weakref.WeakSet()


def opt_in(layer) -> None:
    """A model declares that ``layer`` (an `MLAAttention`) can run a
    row-parallel step: its q reaches the attention unscaled, so a rank
    projects its own rows. Reads no switch: the metadata builder decides
    whether the path runs (`turn_on`)."""
    _opted_in.add(layer)


def turn_on(layer) -> None:
    """The metadata builder's answer for ``layer``: row-parallel steps run.
    The memory profile's hold reads it (`is_on`)."""
    _turned_on.add(layer)


def is_on(layer) -> bool:
    return layer in _turned_on


def layer_blocker(layer) -> str | None:
    """Why ``layer`` cannot run a row-parallel DSA prefill step, or None.
    It runs the "q" transport's QREP kernels -- the group-head q_proj and
    absorb, the q RoPE / KV-cache writer, the native whole-row persistent
    plan, the BF16 head-major V projection -- over this rank's rows. Read
    after the weights load."""
    checks = (
        (layer in _opted_in, "it did not opt in"),
        (layer.dcp_world_size > 1, "DCP is off"),
        (layer.qrep_enabled, "no query replication"),
        (
            layer.pbm_enabled and layer.W_V_dcp_scale is None,
            "no BF16 group V projection",
        ),
        (layer.dcp_sparse_prefill_plan_native, "no native persistent plan"),
        (
            not (layer.use_seg_mla or layer.kv_shuffled or layer._fused_q_head_pad),
            "a padded or shuffled q_out or KV layout",
        ),
        (layer.kv_format is None, "a KV cache format of its own"),
        (layer.kv_cache_dtype.startswith("fp8"), "a non-fp8 KV cache"),
    )
    for ok, why in checks:
        if not ok:
            return f"layer {layer.layer_num}: {why}"
    return None


@dataclass
class DsaRowParallel:
    """A row-parallel prefill step, built by the metadata builder and carried
    as the step's DCP sparse prefill transport (`dcp_sparse_prefill_kv`):
    this rank's rows of ``num_tokens`` (``split``, the indexer's own
    `RowSplit.of`), the gathered KV's layout (``kv``, a `DcpSparsePrefillKV`),
    and the attention's arguments over this rank's rows. ``kv_indptr`` is the
    rows' ``sparse_kv_indptr`` rebased to 0; their candidates start at
    ``kv_base`` of ``sparse_kv_indices``."""

    num_tokens: int
    split: "RowSplit"
    kv: "DcpSparsePrefillKV"
    kv_base: int
    kv_indptr: torch.Tensor  # int32 [end - first + 1]
    cu_seqlens_q: torch.Tensor  # int32 [end - first + 1]
    last_page_lens: torch.Tensor  # int32 [end - first]
    no_slots: torch.Tensor  # int64 [end - first], all -1
    work: Mapping[str, torch.Tensor]
    # A front step (ATOM_DSA_ROW_PARALLEL_PREFILL_FRONT): ``kv`` carries the
    # new rows, which the q tail writes at these rows of `local_kv`'s block.
    new_slots: torch.Tensor | None = None  # int64 [end - first], kv.rows_pad + i

    @property
    def num_rows(self) -> int:
        return self.split.end - self.split.first

    @property
    def front(self) -> bool:
        return self.new_slots is not None


def with_new_rows(kv, cached_lens, seqlens_q, new_stride: int, device):
    """``kv`` (a `DcpSparsePrefillKV` planned over ``cached_lens``) with the
    step's new tokens after each rank's shard, ``new_stride`` rows a rank
    (``RowSplit.of``)."""
    cached_lens = np.asarray(cached_lens, dtype=np.int64)
    seqlens_q = np.asarray(seqlens_q, dtype=np.int64)
    if new_stride < 1 or cached_lens.shape != seqlens_q.shape:
        raise ValueError(
            f"new rows: stride {new_stride}, {cached_lens.shape} cached lens, "
            f"{seqlens_q.shape} new lens"
        )
    first = np.zeros_like(seqlens_q)
    np.cumsum(seqlens_q[:-1], out=first[1:])
    meta = np.stack([cached_lens, first, seqlens_q]).astype(np.int32)
    return replace(
        kv, new_stride=new_stride, new_meta=upload_numpy(meta.reshape(-1), device)
    )


def local_kv(kv_cache: torch.Tensor, plan) -> torch.Tensor:
    """This rank's block of a gathered KV with new rows, ``[block_rows, d]``:
    its shard read from ``kv_cache``, then ``new_stride`` rows for the caller
    to write its rows' new KV into."""
    d = kv_cache.shape[-1]
    local = torch.empty(
        (plan.block_rows, d), dtype=kv_cache.dtype, device=kv_cache.device
    )
    torch.index_select(
        kv_cache.view(-1, d).view(torch.uint8),
        0,
        plan.slot_ids,
        out=local[: plan.rows_pad].view(torch.uint8),
    )
    return local


@triton.jit(do_not_specialize=["num_tokens", "block_rows", "rows_pad", "new_stride"])
def _write_new_kv_kernel(
    kv,  # int32 words [world * block_rows, WORDS]
    kv_cache,  # int32 words [slots, WORDS]
    slot_mapping,  # int64 [num_tokens]
    num_tokens,
    block_rows,
    rows_pad,
    new_stride,
    kv_stride: tl.int64,
    cache_stride: tl.int64,
    WORDS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token = tl.program_id(0)
    slot = tl.load(slot_mapping + token)
    row = (token // new_stride) * block_rows + rows_pad + token % new_stride
    cols = tl.arange(0, BLOCK)
    mask = (cols < WORDS) & (slot >= 0)
    words = tl.load(kv + row * kv_stride + cols, mask=mask)
    tl.store(kv_cache + slot * cache_stride + cols, words, mask=mask)


def write_new_kv(kv, kv_cache, slot_mapping, plan) -> None:
    """``kv_cache[slot_mapping[j]] =`` token ``j``'s row of the gathered
    ``kv`` for every slot >= 0: this rank's owned slots of the step's new
    tokens, the codes their own ranks wrote. Bytes are copied."""
    d = kv_cache.shape[-1]
    assert kv.shape[-1] == d and d % 4 == 0 and plan.new_stride > 0
    assert slot_mapping.dtype == torch.int64
    num_tokens = slot_mapping.shape[0]
    if num_tokens == 0:
        return
    src = kv.reshape(-1, d).view(torch.int32)
    dst = kv_cache.view(-1, d).view(torch.int32)
    words = d // 4
    _write_new_kv_kernel[(num_tokens,)](
        src,
        dst,
        slot_mapping,
        num_tokens,
        plan.block_rows,
        plan.rows_pad,
        plan.new_stride,
        src.stride(0),
        dst.stride(0),
        WORDS=words,
        BLOCK=triton.next_power_of_2(words),
    )


def warm_write_new_kv(width: int, device) -> None:
    """Compile `write_new_kv` for ``width``-byte KV rows with one unowned
    token: dummy runs build no plan, so the first live front step would JIT
    it."""
    rows = torch.zeros(1, width, dtype=torch.uint8, device=device)
    no_slot = torch.full((1,), -1, dtype=torch.int64, device=device)
    plan = SimpleNamespace(block_rows=1, rows_pad=0, new_stride=1)
    write_new_kv(rows, rows, no_slot, plan)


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


def prefill(layer, q, k_nope, k_rope, positions, q_scale, kv_cache, attn_metadata):
    """``layer``'s row-parallel DSA prefill step (the step's
    ``dcp_sparse_prefill_kv`` is a `DsaRowParallel`): this rank's rows, all
    the group's heads, over each row's whole top-k of the gathered KV; then
    each rank's heads of every row, by one all-to-all. Returns what the "q"
    sparse prefill does.

    On a front step (`DsaRowParallel.front`) only this rank's rows of
    ``k_nope`` and ``k_rope`` are read: they are all the front computed."""
    from atom.model_ops import attention_mla as mla
    from atom.model_ops.dcp_ops import dcp_all_gather, dcp_gather_sparse_prefill_kv

    plan = attn_metadata.dcp_sparse_prefill_kv
    if not is_on(layer):
        raise RuntimeError(
            f"layer {layer.layer_num}: a row-parallel prefill step reached a "
            "sparse MLA layer the builder did not turn it on for"
        )
    if (
        q_scale is not None
        or kv_cache.numel() == 0
        or attn_metadata.dtype_q != kv_cache.dtype
    ):
        raise RuntimeError(
            f"layer {layer.layer_num}: a row-parallel prefill takes a BF16 q "
            f"and an fp8 cache of q_out's dtype, got q_scale "
            f"{None if q_scale is None else tuple(q_scale.shape)}, cache "
            f"{kv_cache.dtype} x {kv_cache.numel()}, q_out {attn_metadata.dtype_q}"
        )
    own = slice(plan.split.first, plan.split.end)
    width = layer.kv_lora_rank + layer.qk_rope_head_dim
    # Every new token's KV at the slots this rank owns, by the writer and
    # with the codes the "q" transport's QREP step writes it with. Its
    # query side is a one-head stand-in. A front step writes this rank's
    # rows' codes after its shard of the gathered KV instead (the q tail).
    tokens = k_nope.shape[0]
    if plan.front:
        local = local_kv(kv_cache, plan.kv)
        tail_cache, tail_slots = local, plan.new_slots
    else:
        tail_cache, tail_slots = kv_cache, plan.no_slots
        mla.fused_qk_rope_concat_and_cache_mla(
            k_rope.new_empty(layer.kv_lora_rank).expand(tokens, 1, -1),
            k_rope.new_zeros((tokens, 1, layer.qk_rope_head_dim)),
            k_nope,
            k_rope,
            kv_cache.view(kv_cache.shape[0], -1, width),
            torch.empty(
                (tokens, 1, width), dtype=attn_metadata.dtype_q, device=q.device
            ),
            attn_metadata.slot_mapping,
            layer._k_scale,
            layer._q_scale,
            positions,
            layer.rotary_emb.cos_cache,
            layer.rotary_emb.sin_cache,
            is_neox=layer.rotary_emb.is_neox_style,
            is_nope_first=True,
            compute_all_q_rope=False,
        )
    # This rank's rows' query for all the group's heads, as QREP projects
    # it; the rows write no KV (their slots are -1 here), or on a front
    # step their KV into `local`.
    absorb = layer._absorb_into_q_out(kv_cache, attn_metadata.dtype_q)
    q_nope, q_rope = layer._q_proj_and_k_up_proj(
        q[own], group=True, k_up_proj=not absorb
    )
    q_out = layer._write_q_out(
        q_nope,
        q_rope,
        k_nope[own],
        k_rope[own],
        positions[own],
        tail_cache,
        attn_metadata,
        True,
        tail_slots,
        absorb_into_q_out=absorb,
    )
    if plan.front:
        kv = dcp_all_gather(layer.dcp_group, local, 0).unsqueeze(1)
        write_new_kv(kv, kv_cache, attn_metadata.slot_mapping, plan.kv)
    else:
        kv = dcp_gather_sparse_prefill_kv(layer.dcp_group, kv_cache, plan.kv)
    kernel_q = layer._pad_sparse_prefill_query_heads(q_out)
    o = torch.empty(
        (plan.num_rows, kernel_q.shape[1], layer.kv_lora_rank),
        dtype=layer.dtype,
        device=q.device,
    )
    mla.mla_decode_fwd(
        kernel_q,
        kv.view(-1, 1, 1, width),
        o,
        plan.cu_seqlens_q,
        plan.kv_indptr,
        attn_metadata.sparse_kv_indices[plan.kv_base :],
        plan.last_page_lens,
        1,
        page_size=1,
        num_kv_splits=mla.mla_dcp_sparse_prefill_kv_splits(False, layer.dcp_world_size),
        sm_scale=layer.scale,
        q_scale=layer._q_scale,
        kv_scale=layer._k_scale,
        return_lse=False,
        # The builder's whole-row plan of these rows (native width).
        has_partials=False,
        **plan.work,
    )
    o = layer._restore_sparse_prefill_query_heads(o, layer.qrep_num_heads)
    # Head-major with a tail past this rank's rows: every rank sends
    # `stride` rows of each destination's heads.
    projected = torch.empty(
        (layer.qrep_num_heads, plan.split.stride, layer.W_V_dcp.shape[1]),
        dtype=torch.bfloat16,
        device=q.device,
    )
    mla._aiter_triton_bf16_bmm(
        o.transpose(0, 1), layer.W_V_dcp, YQ=projected[:, : plan.num_rows]
    )
    out = rows_to_heads(projected, q.shape[0], layer.dcp_group)
    return layer.o_proj(out)


def scratch_bytes(
    kv_max_rows: int,
    dcp_world_size: int,
    num_tokens: int,
    *,
    local_heads: int,
    padded_heads: int,
    kv_lora_rank: int,
    rope_dim: int,
    v_head_dim: int,
) -> int:
    """What a row-parallel step of ``num_tokens`` new tokens adds in one layer, for
    the memory profile, whose dummy run attends nothing: the fp8 gathered KV
    at the cap and this rank's share of it, then over this rank's rows the
    fp8 query (and its kernel-width copy), the bf16 output, the projected V
    sent and received, and every row of this rank's heads."""
    d = kv_lora_rank + rope_dim
    rows = -(-num_tokens // dcp_world_size)
    query = rows * local_heads * d + (
        rows * padded_heads * d if padded_heads > local_heads else 0
    )
    return (
        (kv_max_rows + -(-kv_max_rows // dcp_world_size)) * d
        + query
        + rows * padded_heads * kv_lora_rank * 2
        + 2 * rows * local_heads * v_head_dim * 2
        + num_tokens * (local_heads // dcp_world_size) * v_head_dim * 2
    )
