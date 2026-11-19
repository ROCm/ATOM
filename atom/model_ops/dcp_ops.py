# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.

"""DCP (Decode Context Parallel) communication ops for ATOM.

Three backends combine the per-rank partial attention outputs into the global
softmax, selected by ``DCPConfig.comm_backend``:

  * ``ag_rs``   -- AllGather LSE -> correct local output -> ReduceScatter (2 calls)
  * ``a2a``     -- packed output+LSE in one all-to-all, or head-major output
                   and fp32 LSE in separate all-to-alls; combine locally
  * ``mailbox`` -- small decode merges in aiter's FlyDSL mailbox combine, which
    stores straight into the owners' IPC-mapped memory (no collective call);
    everything else as ``a2a``

The backends implement the same LSE-weighted sum with floating-point
differences from accumulation order.

Also here: the sparse indexer's DCP support -- the decode candidate exchange
(fused into one aiter op) and the sparse-prefill owned-slot filter, which the
"q" prefill transport merges like decode -- and the "kv" prefill transport,
which all-gathers the step's KV rows instead and needs no merge.
"""

import functools
import logging
from dataclasses import dataclass

import numpy as np
import torch
import triton
import triton.language as tl

from atom.config import get_current_atom_config
from atom.distributed.dcp_layout import (  # noqa: F401
    dcp_global_pos,
    dcp_local_index,
    dcp_owner_rank,
    get_dcp_local_seq_lens,
)
from atom.distributed.dcp_utils import get_dcp_group, get_dcp_world_size
from atom.model_ops.indexer.layout import MFMA, PRESHUFFLE
from atom.utils import envs, upload_numpy
from atom.utils.forward_context import get_published_dcp_local_context_lens

logger = logging.getLogger("atom")

# Token-ownership arithmetic lives in ``dcp_layout`` so P/D relayout can share
# it without importing Triton. Re-exported here for existing attention callers.

_AG_CUSTOM_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def _ag_custom_view_dtype(x: torch.Tensor) -> torch.dtype | None:
    """Float dtype to reinterpret `x` as for aiter's custom all-gather.

    The custom kernel dispatches on a float enum (fp32/fp16/bf16) and raises on
    anything else, even though an all-gather is a pure copy that only cares
    about element width. The fp8 query therefore has to be viewed first; 8-bit
    payloads have no 8-bit entry in the enum, so they pair up into fp16, which
    needs an even trailing dim. Returns None when no safe view exists.
    """
    if x.dtype in _AG_CUSTOM_DTYPES:
        return x.dtype
    itemsize = x.element_size()
    if itemsize == 4:
        return torch.float32
    if itemsize == 2:
        return torch.float16
    if itemsize == 1 and x.shape[-1] % 2 == 0:
        return torch.float16
    return None


def dcp_all_gather(cp_group, x: torch.Tensor, dim: int) -> torch.Tensor:
    """AllGather that prefers aiter's custom collective over pynccl.

    ``GroupCoordinator.all_gather`` takes ``use_custom=False`` by default, so
    every DCP gather lands on pynccl. At decode payloads that is the wrong
    trade: the nccl kernel carries a fixed ~5us launch bubble on each side, so
    gathering a few KB of LSE costs more than the custom kernel spends on a
    1.5MB reduce-scatter. The device communicator picks the custom kernel when
    the shape qualifies (dim 0 or last dim, 16B-aligned, within the registered
    pool) and falls back to pynccl otherwise, with identical concat-along-`dim`
    semantics either way.
    """
    device_comm = getattr(cp_group, "device_communicator", None)
    view_dtype = _ag_custom_view_dtype(x) if device_comm is not None else None
    if view_dtype is None:
        return cp_group.all_gather(x, dim=dim)
    if view_dtype is x.dtype:
        return device_comm.all_gather(x, dim)
    # Viewing narrows the trailing dim, so only a last-dim gather sees a
    # different split; both land on the same byte layout after the view back.
    return device_comm.all_gather(x.view(view_dtype), dim).view(x.dtype)


def dcp_all_gather_ready(cp_group) -> "torch.cuda.Event | None":
    """Mark "everything queued so far is done" for side-stream gathers, or None.

    The point at which a gather may start; it is taken before the work the gather
    should hide behind is queued, and passed to ``DcpAllGatherHandle`` after, so
    the gather depends on the former and not on the latter. None (overlap off)
    unless ``ATOM_DCP_PREFILL_KV_AG_OVERLAP`` is set. Also None when the group
    borrows another group's communicators (``AITER_REUSE_IDENTICAL_COMM_GROUPS``
    with ``tp == dcp``): the custom collective's input pool and signal state
    belong to the communicator, so a side-stream gather would race the TP
    all-reduce on the same pool. And None while a CUDA graph is being captured,
    where a second stream is a fork/join problem of its own.
    """
    if (
        not envs.ATOM_DCP_PREFILL_KV_AG_OVERLAP
        or getattr(cp_group, "reuse_from", None) is not None
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    ready = torch.cuda.Event()
    ready.record(torch.cuda.current_stream())
    return ready


_side_stream: torch.cuda.Stream | None = None


class DcpAllGatherHandle:
    """A DCP all-gather in flight on the side stream; ``wait()`` joins it.

    Every handle shares ONE side stream, so the gathers of a rank run in the
    order they were started, and that order is the program order every rank
    follows -- the custom collective needs all ranks to enter the same gather
    together, and one stream per communicator keeps it so. ``produce`` (the
    input's own gather kernel) runs there too, so none of it queues ahead of
    the caller's compute.

    The handle owns the cross-stream bookkeeping: the side stream starts after
    ``ready`` (so the cache and metadata ``produce`` reads are ready), and
    ``wait()`` makes the caller's stream follow the gather and marks the result
    as used there, so the allocator does not recycle it for the side stream
    while the caller still reads it.
    """

    def __init__(self, cp_group, produce, dim: int, ready: "torch.cuda.Event"):
        global _side_stream
        if _side_stream is None:
            # High priority: HIP maps streams onto a few HW queues by creation
            # order, and a normal-priority side stream can land on the main
            # stream's queue, where nothing runs beside the flash kernels.
            _side_stream = torch.cuda.Stream(priority=-1)
        _side_stream.wait_event(ready)
        with torch.cuda.stream(_side_stream):
            self._out = dcp_all_gather(cp_group, produce(), dim)
            self._done = torch.cuda.Event()
            self._done.record(_side_stream)

    def wait(self) -> torch.Tensor:
        stream = torch.cuda.current_stream()
        stream.wait_event(self._done)
        self._out.record_stream(stream)
        return self._out


def dcp_all_gather_query_heads(cp_group, q: torch.Tensor) -> torch.Tensor:
    """AllGather decode Q ``[tokens, heads, head_dim]`` over the DCP group's heads.

    Flattened to 2-D so the gather lands on the last dim. aiter's custom
    collective only serves dim 0 and the last dim, and its last-dim variant
    concatenates rank-major -- which for a ``[tokens, heads*head_dim]`` view
    is exactly head-dim concat. Gathering the 3-D tensor on dim=1 instead
    both misses the custom kernel and makes the pynccl path materialise an
    extra reshape copy of the gathered result.
    """
    tokens, _, head_dim = q.shape
    if not q.is_contiguous():
        return cp_group.all_gather(q, dim=1)
    gathered = dcp_all_gather(cp_group, q.reshape(tokens, -1), -1)
    return gathered.view(tokens, -1, head_dim)


@triton.jit
def _dcp_prefill_query_reorder_pad_kernel(
    X,
    Y,
    tokens,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    WORLD: tl.constexpr,
    PADDED: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Y[token] = the token's rows of every rank's X, end to end, then zeros up
    to PADDED heads; each program copies BLOCK contiguous elements of it."""
    token = tl.program_id(0).to(tl.int64)
    column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    owner = (column // (HEADS * DIM)).to(tl.int64)
    local = column % (HEADS * DIM)
    value = tl.load(
        X + owner * tokens * HEADS * DIM + token * HEADS * DIM + local,
        mask=column < WORLD * HEADS * DIM,
        other=0,
    )
    tl.store(Y + token * PADDED * DIM + column, value, mask=column < PADDED * DIM)


def dcp_all_gather_prefill_query_heads(cp_group, q: torch.Tensor, padded_heads: int):
    """Gather prefill Q and pad heads without an intermediate token-major copy.

    BF16 Q is produced contiguous. Gather it on the first dimension, preserving
    rank-major storage, then fuse rank-to-token reorder and zero padding. The
    collective retains its existing size/topology fallback and synchronization.
    Other layouts/dtypes keep the existing gather-plus-pad behavior.
    """
    tokens, heads, dim = q.shape
    world = cp_group.world_size
    real_heads = heads * world
    assert padded_heads >= real_heads
    if q.dtype != torch.bfloat16 or not q.is_contiguous() or tokens == 0:
        gathered = cp_group.all_gather(q, dim=1)
        return torch.nn.functional.pad(gathered, (0, 0, 0, padded_heads - real_heads))
    if padded_heads == real_heads:
        return dcp_all_gather_query_heads(cp_group, q)
    gathered = dcp_all_gather(cp_group, q, 0)
    out = torch.empty((tokens, padded_heads, dim), dtype=q.dtype, device=q.device)
    # Reinterpret as integers to preserve every BF16 bit, including NaN payloads.
    # One 16-byte access a lane across the program's waves: the copy runs as
    # fully coalesced vector loads/stores over the flat [padded_heads * dim] row.
    num_warps = 4
    block = num_warps * 64 * (16 // out.element_size())
    _dcp_prefill_query_reorder_pad_kernel[
        (tokens, triton.cdiv(padded_heads * dim, block))
    ](
        gathered.view(torch.int16),
        out.view(torch.int16),
        tokens,
        heads,
        dim,
        world,
        padded_heads,
        block,
        num_warps=num_warps,
    )
    return out


class CPTritonContext:
    """Cache compiled Triton kernel to avoid recompilation on every call."""

    def __init__(self):
        self.inner_kernel = None

    def call_kernel(self, kernel, grid, *regular_args, **const_args):
        if self.inner_kernel is None:
            self.inner_kernel = kernel[grid](*regular_args, **const_args)
        else:
            self.inner_kernel[grid](*regular_args)


@triton.jit
def _correct_attn_cp_out_kernel(
    outputs_ptr,
    new_output_ptr,
    lses_ptr,
    vlse_ptr,
    outputs_stride_B,
    outputs_stride_H,
    outputs_stride_D,
    lses_stride_N,
    lses_stride_B,
    lses_stride_H,
    lse_idx,
    HEAD_DIM: tl.constexpr,
    N_ROUNDED: tl.constexpr,
):
    """Correct local rank's attention output using all-gathered LSEs.

    For each (batch, head):
      1. global_lse = logsumexp(lse_0, ..., lse_{N-1})
      2. factor = exp(local_lse - global_lse)
      3. output *= factor

    After ReduceScatter(sum), the corrected outputs from all ranks
    combine into the final attention output.
    """
    batch_idx = tl.program_id(axis=0).to(tl.int64)
    head_idx = tl.program_id(axis=1).to(tl.int64)
    d_offsets = tl.arange(0, HEAD_DIM)
    num_n_offsets = tl.arange(0, N_ROUNDED)

    lse_offsets = (
        num_n_offsets * lses_stride_N
        + batch_idx * lses_stride_B
        + head_idx * lses_stride_H
    )

    lse = tl.load(lses_ptr + lse_offsets)
    lse = tl.where(
        (lse != lse) | (lse == float("inf")),  # noqa: PLR0124 - Triton NaN check
        -float("inf"),
        lse,
    )

    lse_max = tl.max(lse, axis=0)
    lse_max = tl.where(lse_max == -float("inf"), 0, lse_max)
    lse -= lse_max
    lse_exp = tl.exp(lse)
    lse_acc = tl.sum(lse_exp, axis=0)
    global_lse = tl.log(lse_acc) + lse_max

    lse_out_offset = batch_idx * lses_stride_B + head_idx * lses_stride_H
    tl.store(vlse_ptr + lse_out_offset, global_lse)

    local_lse_offset = (
        lse_idx * lses_stride_N + batch_idx * lses_stride_B + head_idx * lses_stride_H
    )
    local_lse = tl.load(lses_ptr + local_lse_offset)
    lse_diff = local_lse - global_lse
    lse_diff = tl.where(
        (lse_diff != lse_diff)  # noqa: PLR0124 - Triton NaN check
        | (lse_diff == float("inf")),
        -float("inf"),
        lse_diff,
    )
    factor = tl.exp(lse_diff)

    output_offsets = (
        batch_idx * outputs_stride_B
        + head_idx * outputs_stride_H
        + d_offsets * outputs_stride_D
    )
    output = tl.load(outputs_ptr + output_offsets)
    output = output * factor
    # A rank that owns no candidate for this row has local_lse=-inf -> factor=0,
    # and its attention output is NaN (0/0 in the kernel's acc/e_sum). NaN*0=NaN
    # would poison the ReduceScatter sum, so force the empty-rank contribution to
    # 0. Matches vLLM's cp merge kernel; covers both decode and prefill so callers
    # need no separate NaN scrub.
    output = tl.where(factor == 0.0, 0.0, output)
    tl.store(new_output_ptr + output_offsets, output)


def correct_attn_out(out, lses, cp_rank, ctx=None):
    """Correct local rank's attention output using all-gathered LSEs.

    Args:
        out: [B, H, D] local attention output
        lses: [N, B, H] all-gathered LSE values
        cp_rank: this rank's index in the CP group
        ctx: optional CPTritonContext to cache compiled kernel

    Returns:
        (out, lse): corrected output [B, H, D] and global LSE [B, H]
    """
    B, H, D = out.shape
    N = lses.shape[0]
    assert (N & (N - 1)) == 0, f"cp world size must be a power of two, got {N}"

    lse = torch.empty_strided(
        (B, H), (lses.stride(1), lses.stride(2)), device=lses.device, dtype=lses.dtype
    )

    grid = (B, H, 1)
    regular_args = (
        out,
        out,
        lses,
        lse,
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lses.stride(0),
        lses.stride(1),
        lses.stride(2),
        cp_rank,
    )
    const_args = {"HEAD_DIM": D, "N_ROUNDED": N}

    if ctx is not None:
        ctx.call_kernel(_correct_attn_cp_out_kernel, grid, *regular_args, **const_args)
    else:
        _correct_attn_cp_out_kernel[grid](*regular_args, **const_args)

    return out, lse


def cp_lse_ag_out_rs(cp_attn_out, cp_attn_lse, cp_group, ctx=None):
    """AG+RS backend: AllGather LSE -> Triton correct -> ReduceScatter output.

    Args:
        cp_attn_out: [B, H_full, D] local attention output (full heads after AG Q)
        cp_attn_lse: [B, H_full] local LSE values
        cp_group: DCP communication group (GroupCoordinator)
        ctx: optional CPTritonContext to cache compiled kernel

    Returns:
        output: [B, H_local, D] corrected output with local heads only
    """
    if cp_group.world_size == 1:
        return cp_attn_out

    cp_attn_lse = cp_attn_lse.contiguous()
    lses = dcp_all_gather(cp_group, cp_attn_lse, 0)
    lses = lses.reshape((cp_group.world_size,) + cp_attn_lse.shape)

    out, _ = correct_attn_out(cp_attn_out, lses, cp_group.rank_in_group, ctx=ctx)

    out = out.movedim(1, 0).contiguous()  # [B, H_full, D] -> [H_full, B, D]
    out = cp_group.reduce_scatter(out, dim=0)
    out = out.movedim(0, 1).contiguous()  # [H_local, B, D] -> [B, H_local, D]
    return out


# ─────────────────────────────────────────────── A2A merge backend ──
#
# All-to-All backend for the DCP output merge.
#
# The AG+RS backend (``cp_lse_ag_out_rs``) needs two collectives, and the reason is
# ``ReduceScatter``'s reduce op: it can only be a predefined ``sum``/``max``, never
# an LSE-weighted combine. To use ``sum`` the weights must already be applied, and
# computing them needs ``global_lse``, which needs every rank's LSE -- hence the
# AllGather LSE that comes first.
#
# A2A sidesteps that by not asking the network to reduce at all. The all-to-all is
# a pure permutation: it relocates data so that every partial for a given head
# lands on the one rank that owns that head. The weighting and the sum then happen
# in a local kernel, where arbitrary math is allowed. Packed A2A sends output
# and LSE together in one collective. Head-major A2A instead sends the already
# contiguous output and the fp32 LSE in separate collectives.
#
# Both layouts implement the same weighted sum::
#
#     global_lse[b,h] = log sum_r exp(lse_r[b,h])
#     out[b,h]        = sum_r exp(lse_r[b,h] - global_lse[b,h]) * o_r[b,h]
#
# Floating-point accumulation order can change the result.
#
# Packed A2A saves one collective launch and synchronization compared with AG+RS.
# Head-major A2A uses two collectives but avoids packing the output.


def _lse_pack_slots(dtype: torch.dtype) -> int:
    """How many buffer slots one fp32 LSE needs at this element width."""
    if dtype == torch.float32:
        return 1
    if dtype in (torch.bfloat16, torch.float16):
        return 2
    raise NotImplementedError(f"a2a merge buffer dtype {dtype} not supported")


@triton.jit
def _zero_nonfinite_rows_kernel(
    out_ptr,
    lse_ptr,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    rows,
    HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    ROW_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Zero the (token, head) rows whose LSE is not finite, ROW_BLOCK rows a
    program.

    Stands in for ``o = torch.where(torch.isfinite(lse).unsqueeze(-1), o, 0)``,
    which is five launches (isfinite decomposes into four) and a full
    read-modify-write of ``o``. A non-finite LSE means the row saw no valid KV,
    an edge case, so a tile whose rows are all finite exits after one LSE
    load without touching ``o``.
    """
    # Inactive tail rows use a valid address even though their loads are masked.
    row = tl.program_id(0) * ROW_BLOCK + tl.arange(0, ROW_BLOCK)
    valid = row < rows
    safe_row = tl.where(valid, row, 0).to(tl.int64)
    b = safe_row // HEADS
    h = safe_row % HEADS
    lse = tl.load(lse_ptr + b * lse_stride_b + h * lse_stride_h, mask=valid, other=0.0)
    finite = (lse == lse) & (tl.abs(lse) < float("inf"))  # noqa: PLR0124
    clear = valid & ~finite
    if tl.sum(clear.to(tl.int32), axis=0) == 0:
        return
    base = out_ptr + b * out_stride_b + h * out_stride_h
    for off in range(tl.cdiv(HEAD_DIM, BLOCK)):
        col = off * BLOCK + tl.arange(0, BLOCK)
        keep = col < HEAD_DIM
        tl.store(
            base[:, None] + tl.where(keep, col, 0)[None, :],
            tl.full((ROW_BLOCK, BLOCK), 0, out_ptr.dtype.element_ty),
            mask=clear[:, None] & keep[None, :],
        )


def zero_nonfinite_rows(out: torch.Tensor, lse: torch.Tensor) -> torch.Tensor:
    """Zero non-finite LSE rows in place, preserving finite output bits."""
    assert out.dim() == 3 and lse.dim() == 2, (out.shape, lse.shape)
    assert out.shape[:2] == lse.shape, (out.shape, lse.shape)
    assert out.stride(2) == 1, f"head dim must be contiguous, got {out.stride()}"
    b, h, d = out.shape
    if b == 0 or h == 0:
        return out
    row_block = 32
    _zero_nonfinite_rows_kernel[(triton.cdiv(b * h, row_block),)](
        out,
        lse,
        out.stride(0),
        out.stride(1),
        lse.stride(0),
        lse.stride(1),
        b * h,
        HEADS=h,
        HEAD_DIM=d,
        ROW_BLOCK=row_block,
        BLOCK=min(128, triton.next_power_of_2(d)),
        num_warps=4,
    )
    return out


@triton.jit
def _dcp_a2a_pack_kernel(
    out_ptr,  # [B, H, D]      this rank's partial attention output
    lse_ptr,  # [B, H]         fp32
    owned_counts_ptr,  # [B]   true rank-local sparse counts, or unused
    send_ptr,  # [N, B, H_LOCAL, D + LSE_PACK]
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    send_stride_n,
    send_stride_b,
    send_stride_h,
    H_LOCAL: tl.constexpr,
    H_ROUNDED: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    LSE_PACK: tl.constexpr,
    HAS_OWNED_COUNTS: tl.constexpr,
):
    """Scatter (output, lse) into the per-destination send buffer.

    One program per (token, DESTINATION RANK), handling that destination's whole
    H_LOCAL-head slice: one program per (token, head) leaves the kernel
    launch-bound. Head ``h`` belongs to destination ``h // H_LOCAL`` -- the same
    contiguous split the ReduceScatter path uses, so a rank ends up owning
    exactly the heads it owned before. H_ROUNDED rounds H_LOCAL up to the power of
    two ``tl.arange`` needs; the extra lanes alias lane 0 and are masked on
    store.
    """
    b = tl.program_id(axis=0).to(tl.int64)
    dst = tl.program_id(axis=1).to(tl.int64)

    hb = tl.arange(0, H_ROUNDED)
    h_valid = hb < H_LOCAL
    # Padding lanes alias lane 0, so their loads read lane 0's (valid) data and
    # no pointer is formed past this destination's slice; only stores are masked.
    hb_safe = tl.where(h_valid, hb, 0).to(tl.int64)
    h = dst * H_LOCAL + hb_safe

    d = tl.arange(0, HEAD_DIM)
    src = tl.load(out_ptr + b * out_stride_b + h[:, None] * out_stride_h + d[None, :])

    dst_base = (
        send_ptr + dst * send_stride_n + b * send_stride_b + hb_safe * send_stride_h
    )
    tl.store(dst_base[:, None] + d[None, :], src, mask=h_valid[:, None])

    lse = tl.load(lse_ptr + b * lse_stride_b + h * lse_stride_h)
    if HAS_OWNED_COUNTS:
        # Empty sparse-DCP rows carry one dummy KV slot so persistent metadata
        # remains valid. Neutralize that slot while packing the existing A2A
        # payload; this adds no kernel launch to the decode path.
        lse = tl.where(tl.load(owned_counts_ptr + b) == 0, float("-inf"), lse)
    if LSE_PACK == 1:
        tl.store(dst_base + HEAD_DIM, lse, mask=h_valid)
    else:
        # Split the fp32 into two raw 16-bit halves. Nothing does arithmetic on
        # these slots -- the collective copies bits and the combine kernel puts
        # them back together -- so a bf16 slot is just 16 bits of storage here.
        bits = lse.to(tl.uint32, bitcast=True)
        hi = (bits >> 16).to(tl.uint16).to(dst_base.dtype.element_ty, bitcast=True)
        lo = (bits & 0xFFFF).to(tl.uint16).to(dst_base.dtype.element_ty, bitcast=True)
        tl.store(dst_base + HEAD_DIM, hi, mask=h_valid)
        tl.store(dst_base + HEAD_DIM + 1, lo, mask=h_valid)


@triton.jit
def _dcp_a2a_combine_kernel(
    recv_ptr,
    recv_lse_ptr,
    out_ptr,
    out_lse_ptr,
    recv_stride_n,
    recv_stride_b,
    recv_stride_h,
    recv_lse_stride_n,
    recv_lse_stride_b,
    recv_lse_stride_h,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    N_RANKS,
    HEAD_DIM: tl.constexpr,
    LSE_PACK: tl.constexpr,
    N_ROUNDED: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    """Combine KV shards for one (token, head), with packed or separate LSE."""
    b = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    n = tl.arange(0, N_ROUNDED)
    valid = n < N_RANKS
    n_safe = tl.where(valid, n, 0).to(tl.int64)
    base = recv_ptr + n_safe * recv_stride_n + b * recv_stride_b + h * recv_stride_h
    lse_ptr = (
        recv_lse_ptr
        + n_safe * recv_lse_stride_n
        + b * recv_lse_stride_b
        + h * recv_lse_stride_h
    )
    if LSE_PACK == 1:
        lse = tl.load(lse_ptr, mask=valid, other=float("-inf"))
        lse = lse.to(tl.float32)
    else:
        hi = tl.load(lse_ptr, mask=valid, other=0).to(tl.uint16, bitcast=True)
        lo = tl.load(lse_ptr + 1, mask=valid, other=0).to(tl.uint16, bitcast=True)
        bits = (hi.to(tl.uint32) << 16) | lo.to(tl.uint32)
        lse = bits.to(tl.float32, bitcast=True)
        lse = tl.where(valid, lse, float("-inf"))

    # A rank that owns no KV for this row reports lse=-inf (and o=NaN). Treat any
    # non-finite lse as "contributed nothing" so it cannot reach the accumulator.
    # `x != x` is the NaN test: this Triton has no tl.math.isnan, and it is the
    # same idiom dcp_ops.py already uses.
    lse_is_nan = lse != lse  # noqa: PLR0124
    lse = tl.where(lse_is_nan | (lse == float("inf")), float("-inf"), lse)

    lse_max = tl.max(lse, axis=0)
    # Every rank empty -> max is -inf; subtracting it would make 0/0 = NaN.
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    global_lse = tl.log(tl.sum(tl.exp(lse - lse_max), axis=0)) + lse_max

    if WRITE_LSE:
        tl.store(out_lse_ptr + b * lse_stride_b + h * lse_stride_h, global_lse)

    factor = tl.exp(lse - global_lse)
    # An empty rank already lands on factor == 0 by itself: its lse is -inf, so
    # exp(-inf - finite) is exactly 0. This line is belt-and-braces for the case
    # where global_lse is itself -inf (every rank empty) and the subtraction
    # yields NaN; the load-bearing NaN guard is the vals mask below.
    factor = tl.where((factor != factor) | (~valid), 0.0, factor)  # noqa: PLR0124

    d = tl.arange(0, HEAD_DIM)
    # Padding lanes point at rank zero but must contribute no values.
    vals = tl.load(base[:, None] + d[None, :], mask=valid[:, None], other=0.0).to(
        tl.float32
    )
    # THIS is what stops an empty rank from poisoning the row. aiter returns
    # o=NaN alongside lse=-inf, and NaN * 0 = NaN, so the NaN has to be replaced
    # BEFORE the multiply -- zeroing the weight is not enough.
    vals = tl.where(factor[:, None] == 0.0, 0.0, vals)
    acc = tl.sum(vals * factor[:, None], axis=0)

    tl.store(
        out_ptr + b * out_stride_b + h * out_stride_h + d,
        acc.to(out_ptr.dtype.element_ty),
    )


@triton.jit
def _dcp_a2a_unpack_combine_kernel(
    recv_ptr,
    out_ptr,
    out_lse_ptr,
    recv_stride_n,
    recv_stride_b,
    recv_stride_h,
    out_stride_b,
    out_stride_h,
    lse_stride_b,
    lse_stride_h,
    N_RANKS,
    HEAD_DIM: tl.constexpr,
    LSE_PACK: tl.constexpr,
    N_ROUNDED: tl.constexpr,
    WRITE_LSE: tl.constexpr,
):
    _dcp_a2a_combine_kernel(
        recv_ptr,
        recv_ptr + HEAD_DIM,
        out_ptr,
        out_lse_ptr,
        recv_stride_n,
        recv_stride_b,
        recv_stride_h,
        recv_stride_n,
        recv_stride_b,
        recv_stride_h,
        out_stride_b,
        out_stride_h,
        lse_stride_b,
        lse_stride_h,
        N_RANKS,
        HEAD_DIM,
        LSE_PACK,
        N_ROUNDED,
        WRITE_LSE,
    )


@triton.jit
def _dcp_a2a_unpack_combine_quant_kernel(
    recv_ptr,  # [N, B, H_LOCAL, D + LSE_PACK]  N = source rank (KV shard)
    out_ptr,  # [B, H_LOCAL, D] fp8
    out_scale_ptr,  # [B, 1] fp32, one scale per TOKEN
    recv_stride_n,
    recv_stride_b,
    recv_stride_h,
    out_stride_b,
    out_stride_h,
    N_RANKS,
    HEAD_DIM: tl.constexpr,
    H_LOCAL: tl.constexpr,
    H_ROUNDED: tl.constexpr,
    LSE_PACK: tl.constexpr,
    N_ROUNDED: tl.constexpr,
    FP8_MAX: tl.constexpr,
):
    """Combine + per-token FP8 quant in one launch. ONE PROGRAM PER TOKEN.

    Why the grid changes from (B, H_LOCAL) to (B,): a per-token scale is the max
    over the WHOLE row, i.e. across every local head, so the head axis can no
    longer be split across programs -- a program that sees one head cannot know
    the row max. Folding the quant in therefore costs occupancy (B*H_LOCAL ->
    B programs) and buys the removal of a whole kernel launch. The saved launch
    wins across the whole range: swept under CUDA-graph replay at H_LOCAL=4,
    HEAD_DIM=256, N_RANKS=4, the fused form is 11-17% faster from B=1 to B=512
    and 38-54% faster from B=2048 up, with no B where it loses.

    The combine math is bit-for-bit the unfused kernel; only the store differs.
    Quantizing from the fp32 accumulator rather than a bf16 round trip moves the
    result by up to one bf16 step, and measurably TOWARDS the fp64 reference:
    relative error is 0.998x the unfused path's at B=8/48/256/2048.
    """
    b = tl.program_id(axis=0).to(tl.int64)

    n = tl.arange(0, N_ROUNDED)
    h = tl.arange(0, H_ROUNDED)
    d = tl.arange(0, HEAD_DIM)
    valid = n < N_RANKS
    # The N padding lanes are masked at every load, which is the documented Triton
    # contract. They are also folded onto lane 0 here so no pointer is ever
    # FORMED outside `recv` -- belt and braces, asked for in review, and free:
    # the select folds into the address arithmetic.
    n_safe = tl.where(valid, n, 0)
    # H_LOCAL need not be a power of two (K3: 96/8 = 12). Padding heads alias
    # head 0 instead: they compute head 0's values, which cannot change the row
    # max, and are dropped by the store mask. The N axis cannot do the same,
    # since an aliased rank would be summed twice.
    h_valid = h < H_LOCAL
    h_safe = tl.where(h_valid, h, 0)

    # [N, H] base of each (shard, head) record for this token.
    hbase = (
        recv_ptr
        + n_safe[:, None].to(tl.int64) * recv_stride_n
        + b * recv_stride_b
        + h_safe[None, :].to(tl.int64) * recv_stride_h
    )

    if LSE_PACK == 1:
        lse = tl.load(hbase + HEAD_DIM, mask=valid[:, None], other=float("-inf"))
        lse = lse.to(tl.float32)
    else:
        hi = tl.load(hbase + HEAD_DIM, mask=valid[:, None], other=0).to(
            tl.uint16, bitcast=True
        )
        lo = tl.load(hbase + HEAD_DIM + 1, mask=valid[:, None], other=0).to(
            tl.uint16, bitcast=True
        )
        bits = (hi.to(tl.uint32) << 16) | lo.to(tl.uint32)
        lse = bits.to(tl.float32, bitcast=True)
        lse = tl.where(valid[:, None], lse, float("-inf"))

    # Same non-finite handling as the unfused kernel: a rank that owns no KV for
    # this row reports lse=-inf and o=NaN, and NaN*0 is still NaN, so the NaN has
    # to be killed before the multiply, not after.
    lse_is_nan = lse != lse  # noqa: PLR0124
    lse = tl.where(lse_is_nan | (lse == float("inf")), float("-inf"), lse)

    lse_max = tl.max(lse, axis=0)
    lse_max = tl.where(lse_max == float("-inf"), 0.0, lse_max)
    global_lse = tl.log(tl.sum(tl.exp(lse - lse_max), axis=0)) + lse_max

    factor = tl.exp(lse - global_lse[None, :])
    factor_is_nan = factor != factor  # noqa: PLR0124
    factor = tl.where(factor_is_nan | (~valid[:, None]), 0.0, factor)

    # [N, H, D]. Mask the N padding lanes: N_ROUNDED rounds up to a power of two,
    # so for a non-power-of-two group the high lanes address memory past `recv`.
    # Their factor is already 0, so this changes no result -- it stops the read.
    vals = tl.load(
        hbase[:, :, None] + d[None, None, :], mask=valid[:, None, None], other=0.0
    ).to(tl.float32)
    vals = tl.where(factor[:, :, None] == 0.0, 0.0, vals)
    acc = tl.sum(vals * factor[:, :, None], axis=0)  # [H, D]

    # Per-token scale: reduce over BOTH remaining axes, which is exactly the row
    # o_proj will see once [H, D] is flattened to one activation row.
    # This has to reproduce aiter's per-token quantizer bit for bit: the two are
    # interchangeable for the same activation, and o_proj cannot tell which one
    # produced its input. Three details carry that, none of them cosmetic:
    #
    #   * `* (1 / FP8_MAX)`, not `/ FP8_MAX`. Triton's fdiv on ROCm is 1 ulp off
    #     IEEE here, which moves ~0.1% of elements to an adjacent FP8 code
    #     (measured: 4869 of 4.2M, and 54% of rows get a different scale).
    #     `atom/model_ops/kimi_k3/quant.py` carries the same note.
    #   * one reciprocal, then a multiply per element -- not a divide per element.
    #   * an all-zero row keeps scale 0 and takes a zero reciprocal, so the row
    #     comes out zero instead of NaN. That is what aiter stores at the shapes
    #     this path produces and what `kimi_k3/quant.py` deliberately mirrors;
    #     a non-zero floor here would make the two non-interchangeable for a row
    #     every rank reports empty.
    row_max = tl.max(tl.abs(acc))
    scale = row_max * (1.0 / FP8_MAX)
    inv = tl.where(scale > 0.0, 1.0 / scale, 0.0)
    tl.store(out_scale_ptr + b, scale)

    q = tl.minimum(tl.maximum(acc * inv, -FP8_MAX), FP8_MAX)
    tl.store(
        out_ptr + b * out_stride_b + h_safe[:, None] * out_stride_h + d[None, :],
        q.to(out_ptr.dtype.element_ty),
        mask=h_valid[:, None],
    )


def cp_lse_a2a_head_major(
    cp_attn_out,
    cp_attn_lse,
    cp_group,
    return_lse=False,
    owned_counts=None,
):
    """Exchange contiguous [H, B, D] output and FP32 LSE in two collectives."""
    n_ranks = cp_group.world_size
    assert n_ranks > 1, "head-major prefill requires DCP"
    h_total, b, head_dim = cp_attn_out.shape
    assert h_total % n_ranks == 0
    h_local = h_total // n_ranks
    dtype, dev = cp_attn_out.dtype, cp_attn_out.device
    cp_attn_lse = cp_attn_lse.contiguous().to(torch.float32)
    if owned_counts is not None:
        cp_attn_lse = mask_empty_dcp_lse(cp_attn_lse, owned_counts[:b])
    send, send_lse = cp_attn_out.contiguous(), cp_attn_lse.t().contiguous()
    recv, recv_lse = torch.empty_like(send), torch.empty_like(send_lse)
    group = cp_group.device_group
    torch.distributed.all_to_all_single(recv, send, group=group)
    torch.distributed.all_to_all_single(recv_lse, send_lse, group=group)
    recv = recv.view(n_ranks, h_local, b, head_dim).transpose(1, 2)
    recv_lse = recv_lse.view(n_ranks, h_local, b).transpose(1, 2)
    out = torch.empty((b, h_local, head_dim), dtype=dtype, device=dev)
    out_lse = (
        torch.empty((b, h_local), dtype=torch.float32, device=dev)
        if return_lse
        else None
    )
    _dcp_a2a_combine_kernel[(b, h_local)](
        recv,
        recv_lse,
        out,
        out_lse,
        recv.stride(0),
        recv.stride(1),
        recv.stride(2),
        recv_lse.stride(0),
        recv_lse.stride(1),
        recv_lse.stride(2),
        out.stride(0),
        out.stride(1),
        out_lse.stride(0) if return_lse else 0,
        out_lse.stride(1) if return_lse else 0,
        n_ranks,
        HEAD_DIM=head_dim,
        LSE_PACK=1,
        N_ROUNDED=triton.next_power_of_2(n_ranks),
        WRITE_LSE=return_lse,
    )
    return (out, out_lse) if return_lse else out


@functools.cache
def _log_fused_merge():
    """Say once a process that cp_lse_a2a takes aiter's fused merge."""
    logger.info(
        "DCP merge: aiter's fused all-to-all + LSE combine (cp_group.dcp_lse_merge)"
    )


def cp_lse_a2a(
    cp_attn_out,
    cp_attn_lse,
    cp_group,
    return_lse: bool = False,
    owned_counts=None,
    quant_dtype=None,
):
    """A2A backend: pack -> one all-to-all -> local LSE combine, or the group's
    fused DCP merge (aiter's ``GroupCoordinator.dcp_lse_merge``, not this
    module's ``dcp_lse_merge``) when it takes the inputs.

    Drop-in for ``cp_lse_ag_out_rs``: same inputs, same ``[B, H_local, D]``
    output, same head ownership.

    Args:
        cp_attn_out: ``[B, H, D]`` this rank's partial output over its KV shard.
        cp_attn_lse: ``[B, H]`` matching log-sum-exp; any float dtype, merged
            in fp32.
        cp_group: DCP GroupCoordinator.
        return_lse: also return the merged ``[B, H_local]`` global LSE.
        owned_counts: optional true rank-local sparse-KV count per row. Empty
            rows are masked inside the existing A2A pack kernel.
        quant_dtype: when given (per-token FP8), the combine also quantizes and
            the call returns ``(out_fp8, scale)`` instead of ``out``. This
            deletes the standalone per-token quant launch that o_proj would
            otherwise need -- see ``_dcp_a2a_unpack_combine_quant_kernel``.
            ``scale is None`` in the return means the output came back
            UNQUANTIZED and the caller must quantize as before; that is the
            single-rank shortcut below, not an error. The fused merge does not
            quantize, so this path never asks the group for it.
    """
    # Checked before the single-rank shortcut, not after: that path returns
    # early, so an assertion below it would let the one caller combination this
    # function cannot serve slip through with the LSE silently dropped.
    assert (
        quant_dtype is None or not return_lse
    ), "cp_lse_a2a: the fused-quant combine does not emit LSE"

    n_ranks = cp_group.world_size
    if n_ranks == 1:
        if quant_dtype is not None:
            # Nothing to combine, so there is no kernel to fold the quant into.
            return cp_attn_out, None
        return (cp_attn_out, cp_attn_lse) if return_lse else cp_attn_out

    b, h_total, head_dim = cp_attn_out.shape
    assert h_total % n_ranks == 0, (
        f"a2a merge needs the head count divisible by the DCP size; "
        f"got H={h_total}, N={n_ranks}"
    )
    h_local = h_total // n_ranks
    h_rounded = triton.next_power_of_2(h_local)

    # aiter's fused DCP merge, GroupCoordinator.dcp_lse_merge (ROCm/aiter#7801,
    # gfx1250): the all-to-all and the LSE combine in one kernel over its custom
    # all-reduce scratch, with no pack kernel, no copy-in and no combine kernel.
    # It returns None for inputs it does not take, and the path below runs
    # instead. Both are collectives, so every rank must choose the same way: the
    # group's answer depends only on shapes, dtypes and strides, and the
    # conditions here are the same on every rank. Not under decode TBO
    # (--enable-tbo all): the kernel shares the custom all-reduce's LL scratch
    # and epochs, which two micro-batches on two streams could interleave.
    if quant_dtype is None and not get_current_atom_config().enable_tbo_decode:
        merged = cp_group.dcp_lse_merge(
            cp_attn_out,
            cp_attn_lse.to(torch.float32),
            owned_counts=owned_counts,
            return_lse=return_lse,
        )
        if merged is not None:
            _log_fused_merge()
            return merged

    dtype = cp_attn_out.dtype
    pack = _lse_pack_slots(dtype)
    dev = cp_attn_out.device

    cp_attn_out = cp_attn_out.contiguous()
    cp_attn_lse = cp_attn_lse.contiguous().to(torch.float32)
    has_owned_counts = owned_counts is not None
    if has_owned_counts:
        owned_counts = owned_counts.contiguous()
        assert owned_counts.numel() >= b
    else:
        # HAS_OWNED_COUNTS removes the load at compile time; use an existing
        # device pointer so no placeholder tensor or allocation is introduced.
        owned_counts = cp_attn_lse

    send = torch.empty((n_ranks, b, h_local, head_dim + pack), dtype=dtype, device=dev)
    _dcp_a2a_pack_kernel[(b, n_ranks)](
        cp_attn_out,
        cp_attn_lse,
        owned_counts,
        send,
        cp_attn_out.stride(0),
        cp_attn_out.stride(1),
        cp_attn_lse.stride(0),
        cp_attn_lse.stride(1),
        send.stride(0),
        send.stride(1),
        send.stride(2),
        H_LOCAL=h_local,
        H_ROUNDED=h_rounded,
        HEAD_DIM=head_dim,
        LSE_PACK=pack,
        HAS_OWNED_COUNTS=has_owned_counts,
    )

    # The N axis flips meaning here: it is "destination rank" on the way in and
    # "source rank / KV shard" on the way out.
    recv = torch.empty_like(send)
    torch.distributed.all_to_all_single(recv, send, group=cp_group.device_group)

    if quant_dtype is not None:
        out = torch.empty((b, h_local, head_dim), dtype=quant_dtype, device=dev)
        # [b, 1] is the layout gemm_a8w8 / tgemm.mm expect for a per-token scale.
        out_scale = torch.empty((b, 1), dtype=torch.float32, device=dev)
        _dcp_a2a_unpack_combine_quant_kernel[(b,)](
            recv,
            out,
            out_scale,
            recv.stride(0),
            recv.stride(1),
            recv.stride(2),
            out.stride(0),
            out.stride(1),
            n_ranks,
            HEAD_DIM=head_dim,
            H_LOCAL=h_local,
            H_ROUNDED=h_rounded,
            LSE_PACK=pack,
            N_ROUNDED=triton.next_power_of_2(n_ranks),
            FP8_MAX=float(torch.finfo(quant_dtype).max),
        )
        return out, out_scale

    out = torch.empty((b, h_local, head_dim), dtype=dtype, device=dev)
    out_lse = (
        torch.empty((b, h_local), dtype=torch.float32, device=dev)
        if return_lse
        else send
    )
    _dcp_a2a_unpack_combine_kernel[(b, h_local)](
        recv,
        out,
        out_lse,
        recv.stride(0),
        recv.stride(1),
        recv.stride(2),
        out.stride(0),
        out.stride(1),
        out_lse.stride(0) if return_lse else 0,
        out_lse.stride(1) if return_lse else 0,
        n_ranks,
        HEAD_DIM=head_dim,
        LSE_PACK=pack,
        N_ROUNDED=triton.next_power_of_2(n_ranks),
        WRITE_LSE=return_lse,
    )
    return (out, out_lse) if return_lse else out


def mask_empty_dcp_lse(
    cp_attn_lse: torch.Tensor, owned_counts: torch.Tensor
) -> torch.Tensor:
    """Mark dummy-backed local rows as absent before the DCP softmax merge."""
    return cp_attn_lse.masked_fill(owned_counts[:, None] == 0, float("-inf"))


# ─────────────────────────────────────────── mailbox merge backend ──
#
# aiter's ``dcp_lse_combine`` (FlyDSL, aiter #6972 / #7943, in main from
# 78a14ae5d): one launch in which every rank stores each owner's head rows and
# LSEs straight into the owner's IPC-mapped, sentinel-filled mailbox, then
# polls its own heads and combines them. It replaces pack -> all_to_all_single
# -> combine. Decode only: its peer buffer is sized for the widest decode step,
# capped at the widest merge under _MAILBOX_MAX_ELEMS, and its launch epoch
# lives on each rank, so every rank must launch it the same number of times in
# the same order -- which a DCP group's lock-step decode does, since every
# condition below reads only shapes, dtype and capture state. Only
# graph-captured steps take it: an eager call re-traces the FlyDSL kernel on
# the host every time (~77 ms a call on Kimi-K3 DCP8), which a capture pays
# once. Sparse MLA's empty rows (owned_counts == 0) are masked inside the
# combine through its ``row_counts``.

_MAILBOX_WORKSPACES: dict = {}
# Mailbox merges taken, per workspace. A merge can only take the mailbox inside
# a graph capture, so after capture this is every launch a replay makes.
_MAILBOX_LAUNCHES: dict = {}
# Largest merge (tokens x all heads x head dim) the mailbox takes. Measured on
# MI355X in a CUDA graph against pack -> RCCL all-to-all -> combine: GLM-5.2
# DCP4 (16 x 256) leads at every width up to 512 tokens (8.4e6); Kimi-K3 DCP8
# (12 x 128) leads through 160 tokens (2.0e6), loses at 192, where the
# combine's token tile steps from 4 to 8, and leads again from 384. 2^21 is
# 128 tokens on GLM-5.2 and 170 on Kimi-K3.
_MAILBOX_MAX_ELEMS = 1 << 21


def _mailbox_key(cp_group, heads, dim):
    return (id(cp_group), heads, dim)


def dcp_mailbox_max_tokens(atom_config) -> int:
    """The widest decode step: every sequence verifying all its draft tokens."""
    spec = atom_config.speculative_config
    drafts = (spec.num_speculative_tokens or 0) if spec is not None else 0
    return atom_config.max_num_seqs * (1 + drafts)


def prepare_dcp_mailbox(cp_group, heads, dim, max_tokens) -> bool:
    """Create the shared mailbox workspace of (group, heads a rank, head dim).

    Collective (it maps every rank's peer buffer): call it on every rank of
    ``cp_group`` in the same order, before any CUDA graph is captured. Its
    memory sits outside torch's allocator, so it must exist before the KV
    cache is sized. Returns False on every rank, and the merge stays on
    all-to-all, when the peer memory cannot be allocated or mapped. ``max_tokens`` is
    capped at the widest merge under ``_MAILBOX_MAX_ELEMS``: wider ones take
    all-to-all, so room for them would never be used.
    """
    key = _mailbox_key(cp_group, heads, dim)
    if key in _MAILBOX_WORKSPACES:  # None: tried, and it fell back
        return _MAILBOX_WORKSPACES[key] is not None
    _MAILBOX_WORKSPACES[key] = None
    # Same shapes on every rank, so every rank returns here alike.
    max_tokens = min(
        max_tokens, _MAILBOX_MAX_ELEMS // (cp_group.world_size * heads * dim)
    )
    if max_tokens < 1:
        logger.warning(
            "DCP mailbox: one token of %d heads x %d already exceeds %d elements; "
            "merging with 'a2a'",
            cp_group.world_size * heads,
            dim,
            _MAILBOX_MAX_ELEMS,
        )
        return False
    try:
        from aiter.ops.flydsl.dcp_mailbox import CombineWorkspace
    except ImportError as error:
        raise ImportError(
            "DCP comm_backend 'mailbox' needs aiter with the FlyDSL mailbox "
            "combine (78a14ae5d or later) and FlyDSL >= 0.5.0. Set --dcp-config "
            '\'{"comm_backend": "a2a"}\' to run without it.'
        ) from error
    device = torch.device("cuda", torch.cuda.current_device())
    try:
        # aiter agrees on the allocation and on the IPC mapping across the
        # group before raising, so every rank falls back alike.
        ws = CombineWorkspace(cp_group, device, heads, dim, max_tokens)
    except RuntimeError as error:
        logger.warning("DCP mailbox peer memory: %s; merging with 'a2a'", error)
        return False
    _MAILBOX_WORKSPACES[key] = ws
    logger.info(
        "DCP mailbox merge ready: %d heads a rank x %d, up to %d decode tokens, "
        "%.1f MiB of peer memory",
        heads,
        dim,
        max_tokens,
        ws.peers.bytes.numel() / (1 << 20),
    )
    return True


def _dcp_mailbox_merge(cp_attn_out, cp_attn_lse, cp_group, owned_counts, quant_dtype):
    """The mailbox merge, or None when this call cannot take it."""
    if cp_group.world_size == 1 or not torch.cuda.is_current_stream_capturing():
        return None
    tokens, heads, dim = cp_attn_out.shape
    key = _mailbox_key(cp_group, heads // cp_group.world_size, dim)
    ws = _MAILBOX_WORKSPACES.get(key)
    if (
        ws is None
        or tokens == 0
        or tokens > ws.max_tokens  # capped at _MAILBOX_MAX_ELEMS
        or cp_attn_out.dtype != torch.bfloat16
    ):
        return None
    from aiter.ops.flydsl.dcp_mailbox import dcp_lse_combine

    _MAILBOX_LAUNCHES[key] = _MAILBOX_LAUNCHES.get(key, 0) + 1
    # The combine takes exactly one int32 count per row, where the a2a path
    # accepts any buffer at least `tokens` long.
    out = dcp_lse_combine(
        ws,
        cp_attn_out,
        cp_attn_lse.to(torch.float32).contiguous(),
        base_e=True,
        row_counts=None if owned_counts is None else owned_counts[:tokens],
    )
    # No quantizing combine here: hand back the bf16 rows unquantized, which
    # the caller then quantizes as it would without the fused path.
    return out if quant_dtype is None else (out, None)


def check_dcp_mailbox_launches() -> None:
    """Raise unless every rank of each mailbox group captured the same number
    of mailbox merges. A launch pairs with the same launch on every peer, so a
    rank that took one more would pair each later merge with the wrong call and
    hang at the last one. Collective: call on every rank after graph capture."""
    for key, ws in _MAILBOX_WORKSPACES.items():
        if ws is None:
            continue
        n = _MAILBOX_LAUNCHES.get(key, 0)
        t = torch.tensor([n, -n], dtype=torch.int64, device="cpu")
        # aiter's workspace keeps the DCP group's CPU (gloo) group
        torch.distributed.all_reduce(
            t, op=torch.distributed.ReduceOp.MIN, group=ws.group
        )
        lo, hi = t[0].item(), -t[1].item()
        if lo != hi:
            raise RuntimeError(
                f"DCP mailbox: ranks captured between {lo} and {hi} mailbox "
                f"merges (this rank {n}); replay would pair them wrongly. Set "
                '--dcp-config \'{"comm_backend": "a2a"}\' and report this.'
            )


def dcp_lse_merge(
    cp_attn_out,
    cp_attn_lse,
    cp_group,
    backend="a2a",
    ctx=None,
    owned_counts=None,
    quant_dtype=None,
):
    """Reconstruct the global softmax from the per-rank partials.

    Dispatches to one of the backends above. All compute the same weighted
    sum over KV shards and leave this rank owning the same head slice; they
    differ only in how many collectives it takes (see the A2A section above for
    why one all-to-all can replace AllGather-LSE + ReduceScatter). Equivalent
    math, not bitwise identical.

    ``owned_counts`` is the optional rank-local sparse-KV count per row. Empty
    prefill rows contain a dummy cache slot to keep persistent metadata valid;
    masking only their small LSE tensor here lets the existing merge kernels
    suppress the corresponding output without another full-output pass.

    ``ctx`` is the Triton context the AG+RS backend caches its launches in; the
    a2a backend does not use one.

    ``backend="mailbox"`` takes aiter's mailbox combine in a graph capture
    when its workspace was prepared (``prepare_dcp_mailbox``) and the call
    fits it, else all-to-all. Every input to that choice is the same on every
    rank of the group.
    """
    if backend == "mailbox":
        merged = _dcp_mailbox_merge(
            cp_attn_out, cp_attn_lse, cp_group, owned_counts, quant_dtype
        )
        if merged is not None:
            return merged
        backend = "a2a"
    if backend == "a2a":
        return cp_lse_a2a(
            cp_attn_out,
            cp_attn_lse,
            cp_group,
            owned_counts=owned_counts,
            quant_dtype=quant_dtype,
        )
    assert (
        quant_dtype is None
    ), "dcp_lse_merge: fused-quant combine is only implemented for backend=a2a"
    if owned_counts is not None:
        # AG+RS has no existing kernel before its LSE AllGather. The default
        # A2A path above fuses this mask and remains launch-free.
        cp_attn_lse = mask_empty_dcp_lse(cp_attn_lse, owned_counts)
    return cp_lse_ag_out_rs(cp_attn_out, cp_attn_lse, cp_group, ctx=ctx)


def dcp_gather_compressed_kv(
    kv_cache: torch.Tensor, slot_ids: torch.Tensor
) -> torch.Tensor:
    """Gather this rank's compressed KV entries from the paged cache.

    Local-gather step: the MLA cache stores compressed latent KV as
    ``[num_slots, 1, kv_lora_rank + qk_rope_head_dim]`` (or ``[num_slots, d]``),
    so gathering the local rank's interleaved tokens for a chunk is a plain
    index_select over the token-slot axis. This replaces vLLM's
    ``cp_gather_cache`` custom op (unavailable in the aiter server path).

    Args:
        kv_cache: paged compressed KV cache, token-slot major on dim 0.
        slot_ids: int tensor of absolute slot ids to gather (this rank's local
            tokens for the chunk, in per-seq order).

    Returns:
        [len(slot_ids), kv_lora_rank + qk_rope_head_dim] compressed KV.
    """
    gathered = kv_cache.index_select(0, slot_ids)
    # Collapse any singleton head dim -> [toks, kv_lora_rank + qk_rope_head_dim].
    return gathered.reshape(slot_ids.shape[0], -1)


def dcp_reorg_row_indices(
    padded_local_chunk_seq_lens: np.ndarray,
    real_local_chunk_lens: np.ndarray,
) -> np.ndarray:
    """The reorg of an AllGathered compressed-KV chunk, as a row map.

    Same reordering ``reorg_kvcache`` performs by slicing and concatenating,
    expressed as ``dst_row -> src_row`` so a kernel can apply it in one gather.
    ``reorg_kvcache`` walks the (seq, rank) segments in Python on every layer;
    this walks them once per step in the metadata builder, and the gather then
    rides along with the ``kv_b_proj`` decompress instead of costing two
    ``cat``s of its own.

    Args:
        padded_local_chunk_seq_lens: [bs] per-seq padded local chunk length.
            Uniform across ranks, so it also gives each rank's AllGather block
            size (``toks = sum``) and each seq's offset inside a block.
        real_local_chunk_lens: [bs, dcp] per-(seq, rank) REAL local chunk
            length. Where it falls short of the padded length is exactly the
            padding this map drops.

    Returns:
        int32 [``real_local_chunk_lens.sum()``] rows into the
        ``[toks * dcp, d]`` AllGather buffer, per-seq contiguous and rank-major
        within a seq -- the layout ``cu_seqlens_k`` describes.
    """
    padded = np.asarray(padded_local_chunk_seq_lens, dtype=np.int64).reshape(-1)
    lens = np.asarray(real_local_chunk_lens, dtype=np.int64)
    bs, dcp = lens.shape
    assert padded.shape[0] == bs, (padded.shape, lens.shape)

    toks = int(padded.sum())
    seq_base = np.zeros(bs, dtype=np.int64)
    np.cumsum(padded[:-1], out=seq_base[1:])
    # Rank r's block starts at r * toks, and seq i sits at the same offset
    # inside every block because the padded length is rank-invariant.
    starts = (
        seq_base[:, None] + np.arange(dcp, dtype=np.int64)[None, :] * toks
    ).reshape(-1)

    lens = lens.reshape(-1)  # (seq, rank) row-major == reorg's walk order
    seg_base = np.zeros(lens.shape[0], dtype=np.int64)
    np.cumsum(lens[:-1], out=seg_base[1:])
    # Row `seg_base[s] + j` of the output is row `starts[s] + j` of the input,
    # so a single arange carries the per-segment offset j.
    total = int(lens.sum())
    rows = np.repeat(starts - seg_base, lens) + np.arange(total, dtype=np.int64)
    return rows.astype(np.int32)


def reorg_kvcache(
    allgatered_kv_c_normed: torch.Tensor,
    allgatered_k_pe: torch.Tensor,
    padded_local_chunk_seq_lens_lst: list,
    local_context_lens_allranks: list,
    sum_seq_len: int,
    max_seq_len: int,
    chunk_size: int,
    chunk_idx: int,
    toks: int,
):
    """Reorg + unpad AllGathered compressed KV into per-sequence contiguous
    layout for the attention kernel.

    The AllGather concatenates every rank's local (padded) chunk gather along
    dim 0, so tokens for one sequence are interleaved across the per-rank
    blocks. This walks each seq's per-rank contribution and concatenates them
    back into the original token order, dropping padding.

    e.g.
    allgatered = [T0_0, T0_1, T0_2, T0_3, T1_0, T1_1, ...,      # rank 0 block
                  T0_4, T0_5, pad, pad, T1_2, pad, ...]         # rank 1 block
    -> reorganized = [T0_0, T0_1, T0_2, T0_3, T0_4, T0_5,
                      T1_0, T1_1, T1_2, ...]

    Args:
        padded_local_chunk_seq_lens_lst: per-seq local chunk lengths (padded)
            under the current CP rank.
        local_context_lens_allranks: per-seq local context lengths on each rank.
        sum_seq_len: sum of the per-seq (global) chunk lengths.
        max_seq_len: max per-seq (global) chunk length.
        chunk_size: local padded max context chunk from metadata building.
        chunk_idx: chunk index of the chunked prefill.
        toks: number of tokens per rank's local gather (one AllGather block).
    """
    kv_c_segments = []
    k_pe_segments = []
    src_token_idx = 0
    max_seq_len_check = 0
    for padded_local_chunk_seq_len, local_context_lens in zip(
        padded_local_chunk_seq_lens_lst, local_context_lens_allranks
    ):
        cur_seq_len = 0
        for rank, local_context_len in enumerate(local_context_lens):
            # We split the context into multiple chunks depending on the
            # workspace size, so the last chunk on a shorter rank may be
            # partial: clamp to what actually remains on that rank.
            local_chunk_len = min(
                max(0, local_context_len - chunk_idx * chunk_size),
                padded_local_chunk_seq_len,
            )
            if local_chunk_len != 0:
                kv_c_segment = allgatered_kv_c_normed[
                    rank * toks
                    + src_token_idx : rank * toks
                    + src_token_idx
                    + local_chunk_len
                ]
                k_pe_segment = allgatered_k_pe[
                    rank * toks
                    + src_token_idx : rank * toks
                    + src_token_idx
                    + local_chunk_len
                ]
                kv_c_segments.append(kv_c_segment)
                k_pe_segments.append(k_pe_segment)
                cur_seq_len += local_chunk_len
        max_seq_len_check = max(max_seq_len_check, cur_seq_len)
        src_token_idx += padded_local_chunk_seq_len
    reorganized_kv_c_normed = torch.cat(kv_c_segments, dim=0)
    reorganized_k_pe = torch.cat(k_pe_segments, dim=0)
    assert reorganized_kv_c_normed.shape[0] == sum_seq_len
    assert reorganized_k_pe.shape[0] == sum_seq_len
    assert max_seq_len_check == max_seq_len
    return reorganized_kv_c_normed, reorganized_k_pe


def get_dcp_local_window_lens(
    positions, dcp_size, dcp_rank, cp_kv_cache_interleave_size=1
):
    """Per-DCP-rank local KV length of each query token's causal window.

    The token at global position ``p`` attends to ``[0, p]``; a draft
    position's extra key belongs to a single rank, so the ranks' local lengths
    do not all advance with it. One entry per token of ``positions``; a step of
    one token a sequence reproduces ``get_dcp_local_seq_lens``.
    """
    return get_dcp_local_seq_lens(
        # A scheduled decode token always sees itself; the clip is for callers
        # that do not.
        (positions + 1).clip(min=0),
        dcp_size,
        dcp_rank,
        cp_kv_cache_interleave_size,
    )


def dcp_prefill_slot_mapping(
    block_tables,
    cached_lens,
    context_lens,
    block_size,
    dcp_size,
    dcp_rank,
    cp_kv_cache_interleave_size=1,
):
    """Per-token KV slots for a prefill step, ``-1`` where another rank owns it.

    ``block_tables`` is one ragged per-sequence row per sequence, and the two
    length arrays bound each sequence's span; the result is the flattened token
    axis in sequence order. The body is the slot formula ``dcp_local_index``
    documents above, applied per token -- kept here rather than in the
    attention builder so the rank filter and the addressing it depends on stay
    in one file, and so the builder needs to know nothing about interleaving.

    A loop, not array arithmetic: this axis is a per-rank filter, and no
    configuration in this tree runs ``dcp_size > 1`` to check a vectorized
    rewrite against.
    """
    virtual_block_size = block_size * dcp_size
    slot_mapping = []
    rows = zip(block_tables, cached_lens, context_lens)
    for block_table, cached_seqlen, seqlen in rows:
        for pos in range(cached_seqlen, seqlen):
            if dcp_owner_rank(pos, dcp_size, cp_kv_cache_interleave_size) != dcp_rank:
                slot_mapping.append(-1)
                continue
            local_offset = (
                dcp_local_index(pos, dcp_size, cp_kv_cache_interleave_size) % block_size
            )
            slot_mapping.append(
                block_table[pos // virtual_block_size] * block_size + local_offset
            )
    return slot_mapping


def dcp_local_logits_width(
    max_model_len: int,
    dcp_world_size: int,
    cp_kv_cache_interleave_size: int = 1,
) -> int:
    """Column count of one DCP rank's local indexer logits plane.

    Reserve the longest shard (rank zero). A partial interleave group can give
    it more than ceil(max_model_len / world_size) tokens when S > 1.
    """
    full, tail = divmod(max_model_len, dcp_world_size * cp_kv_cache_interleave_size)
    return full * cp_kv_cache_interleave_size + min(tail, cp_kv_cache_interleave_size)


def dcp_local_context_lens(
    attn_metadata,
    dcp_rank: int,
    dcp_world_size: int,
    cp_kv_cache_interleave_size: int,
    num_rows: int,
) -> torch.Tensor:
    """This rank's LOCAL KV length for each of ``num_rows`` query tokens.

    Matches get_dcp_local_seq_lens / prepare_decode's slot split: each full S*W
    super-block gives every rank S tokens, and the tail remainder is handed out
    S at a time by rank. S=1 -> the round-robin base + (does this rank own the
    +1 tail?) split.

    Depends only on context_lens / S / W / dcp_rank, so it is the same for every
    layer and prepare_decode already computes it on the host. Prefer that
    published buffer -- deriving it here costs 7 elementwise kernels on every
    full-index layer (21 of them on GLM-5.2). The fallback keeps metadata
    builders that do not publish it working.
    """
    local_ctx = get_published_dcp_local_context_lens(attn_metadata, num_rows)
    if local_ctx is not None:
        return local_ctx
    g_ctx = attn_metadata.context_lens
    if g_ctx.shape[0] != num_rows:
        # This fallback only sees per-request lengths; per-draft windows
        # have to come from the published buffer.
        raise ValueError(
            f"no published DCP local context lengths, and context_lens holds "
            f"{g_ctx.shape[0]} rows for {num_rows} query tokens"
        )
    S = cp_kv_cache_interleave_size
    W = dcp_world_size
    full_chunks = g_ctx // (S * W)
    base = full_chunks * S
    remainder = (g_ctx - base * W - dcp_rank * S).clamp(0, S)
    return (base + remainder).to(torch.int32)


@triton.jit
def _dcp_owns(pos, RANK: tl.constexpr, WORLD: tl.constexpr, INTERLEAVE: tl.constexpr):
    """Whether this rank holds the KV of request positions `pos` (-1 = none)."""
    return (pos >= 0) & ((pos // INTERLEAVE) % WORLD == RANK)


@triton.jit
def _owned_dcp_slots(
    pos,
    valid,
    table_row,
    bt_stride_col,
    RANK: tl.constexpr,
    WORLD: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    PAGE: tl.constexpr,
):
    """`(owned, slot)` of request positions `pos` on this rank, read through
    the request's block-table row `table_row`. A table page holds PAGE of the
    rank's tokens, i.e. a virtual page of PAGE * WORLD request positions:

        slot = table[pos // (PAGE*W)] * PAGE + (vb // (W*S)) * S + vb % S,
        vb   = pos % (PAGE*W)
    """
    owned = valid & _dcp_owns(pos, RANK, WORLD, INTERLEAVE)
    virtual_page = PAGE * WORLD
    within = pos % virtual_page
    page = tl.load(table_row + (pos // virtual_page) * bt_stride_col, owned, other=0)
    slot = (
        page * PAGE
        + (within // (WORLD * INTERLEAVE)) * INTERLEAVE
        + within % INTERLEAVE
    )
    return owned, slot


# ---------------------------------------------------------------------------
# DCP decode candidate exchange (fused).
#
# The sequence this replaced reconstructed the GLOBAL top-k on every rank and
# then handed it to the decode filter, which kept only the ~1/W of it the rank
# owns -- W times the tokens actually needed, with (W-1)/W discarded.
#
# The merge emits THIS RANK'S owned physical KV slots directly, already
# localized and compacted, plus the kv_indptr the attention needs. Two
# consequences follow from ownership being positional -- candidate column `c`
# came from rank `c // k_loc`:
#
#   * gids never travel, so the all-gather carries [rows, k_loc] scores instead
#     of [2, rows, k_loc] score+gid -- HALF the payload;
#   * the separate gather that re-read the selected scores out of the logits
#     disappears, because the local top-k emits each score alongside its index.
#
# REQUIRES an aiter exposing `flydsl_dcp_topk_merge` and a
# `top_k_per_row_decode` that takes `values`. There is no fallback: an older
# aiter raises at the first decode.
# ---------------------------------------------------------------------------


def dcp_decode_candidate_exchange_fused(
    attn_metadata,
    padded_q_fp8_decode_tokens: torch.Tensor,
    kv_cache: torch.Tensor,
    weights: torch.Tensor,
    dcp_rank: int,
    num_decode_tokens: int,
    topk_tokens: int,
    max_model_len: int,
    runner_block_size: int,
    stable_topk: bool,
    cp_kv_cache_interleave_size: int,
    out_kv_indices: torch.Tensor,
    out_kv_indptr: torch.Tensor,
    owned_counts: torch.Tensor,
    q_scale: torch.Tensor | None = None,
    kv_scale: torch.Tensor | None = None,
    weights_scale: float = 1.0,
    cache_layout: str = PRESHUFFLE,
) -> None:
    """Score the local shard, exchange scores, emit this rank's owned KV slots.

    Writes ``out_kv_indices`` / ``out_kv_indptr`` / ``owned_counts`` in place and
    leaves topk_indices untouched: the op already did the ownership filter, the
    slot localize and the compaction, so there is nothing left to convert.

    Why the local top-k suffices: fewer tokens outrank a given token locally than
    globally, so a token in the global top-K is in its own rank's local top-K and
    the exchanged candidates contain every global winner this rank owns. Caveat:
    the local top-k is a score-only radix-select whose tie handling differs from
    a gid-ordered tie-break, so when the local boundary (2048th) sits on a score
    tie a tied token may be dropped before the exchange. Exact fp32 score ties
    are rare, so this is a negligible boundary effect, not a systematic loss.

    Only the scoring below is dtype-bound: pass `q_scale`/`kv_scale` to score the
    shard in FP4 instead of FP8. Everything after it -- the local top-k, the
    exchange and the merge -- reads fp32 logits and is the same either way.
    """
    # Imported here, not at module scope, so this module stays importable on a
    # machine without aiter (collection of CPU-only tests, doc builds).
    from aiter.ops.topk import flydsl_dcp_topk_merge, top_k_per_row_decode
    from aiter.ops.triton.pa_mqa_logits import deepgemm_fp8_paged_mqa_logits

    from atom.model_ops.fp4_mqa_ragged_metadata import Fp4MqaRaggedMetadata

    dcp_world_size = get_dcp_world_size()
    # Size everything off num_decode_tokens, the rows this rank actually
    # scheduled -- NOT padded_q_fp8_decode_tokens.shape, which is the padded
    # capture width. Sizing off the padded array walks rows nothing scheduled
    # and hands attention a width it did not ask for (upstream 0b4f1ddba).
    #
    # Rows are query tokens, so the (batch, next_n) query is flattened here and
    # next_n never reaches aiter: its window formula `seqLens[row // next_n] -
    # next_n + row % next_n + 1` advances every rank's LOCAL length once per
    # draft position, but that extra position belongs to one rank. At next_n ==
    # 1 it degenerates to `seqLens[row]` and local_ctx carries the real windows.
    q_rows = padded_q_fp8_decode_tokens.reshape(
        num_decode_tokens, 1, *padded_q_fp8_decode_tokens.shape[2:]
    )
    # One block-table row per query token; both aiter ops address it by row.
    block_tables = attn_metadata.token_block_tables[:num_decode_tokens]

    local_ctx = dcp_local_context_lens(
        attn_metadata,
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        num_decode_tokens,
    )
    l_max = dcp_local_logits_width(
        max_model_len, dcp_world_size, cp_kv_cache_interleave_size
    )
    local_logits = torch.empty(
        [num_decode_tokens, l_max], dtype=torch.float32, device="cuda"
    )
    if q_scale is None:
        deepgemm_fp8_paged_mqa_logits(
            q_rows,
            kv_cache,
            weights[:num_decode_tokens],
            local_logits,
            local_ctx,
            block_tables,
            l_max,
            KVBlockSize=runner_block_size,
            Preshuffle=True,
        )
    elif cache_layout == MFMA:
        from atom.model_ops.dsa_fp4 import opus_logits

        opus_logits(
            q_rows.squeeze(1),
            q_scale[:num_decode_tokens],
            kv_cache,
            kv_scale,
            weights[:num_decode_tokens],
            block_tables,
            attn_metadata.sparse_cu_seqlens_q[: num_decode_tokens + 1],
            local_ctx,
            max_qlen=1,
            max_seq_len=l_max,
            block_size=runner_block_size,
            weight_scale=weights_scale,
            out=local_logits,
        )
    else:
        from aiter.ops.flydsl import flydsl_pa_mqa_logits_fp4

        flydsl_pa_mqa_logits_fp4(
            q_rows,
            q_scale[:num_decode_tokens].unsqueeze(1),
            kv_cache,
            kv_scale,
            weights=weights[:num_decode_tokens],
            max_seq_len=l_max,
            weight_scale=weights_scale,
            kv_block_size=runner_block_size,
            out=local_logits,
            **Fp4MqaRaggedMetadata(
                attn_metadata.sparse_cu_seqlens_q[: num_decode_tokens + 1],
                1,
                block_tables,
            ).kernel_args(
                local_ctx,
                heads=q_rows.shape[-2],
                page_size=runner_block_size,
                max_seq_len=l_max,
            ),
        )

    # k_loc is the constant `topk_tokens`, never the live local length: the
    # exchanged size must be static for CUDAGraph. Short contexts therefore ship
    # (-inf, -1) padding, which the merge drops without any masking here.
    k_loc = topk_tokens
    local_idx = torch.empty(
        num_decode_tokens, k_loc, dtype=torch.int32, device=local_logits.device
    )
    send = torch.empty(
        num_decode_tokens, k_loc, dtype=torch.float32, device=local_logits.device
    )
    # The merge op allocates no device scratch of its own, so the caller owns
    # its staging buffer -- same lifetime as the three above.
    staging = torch.empty(
        num_decode_tokens, k_loc, dtype=torch.int32, device=local_logits.device
    )
    top_k_per_row_decode(
        local_logits,
        1,  # next_n: one row per query token, windows come from local_ctx
        local_ctx,
        local_idx,
        num_decode_tokens,
        local_logits.stride(0),
        local_logits.stride(1),
        k_loc,
        stable=stable_topk,
        values=send,
    )

    # Keep score bits and rank order in the merge's [rows, world * k_loc] layout.
    # The custom gather writes it directly; fallback collectives may still
    # materialize the layout internally.
    gathered_sc = dcp_all_gather(get_dcp_group(), send, -1)

    flydsl_dcp_topk_merge(
        gathered_sc,
        local_idx,
        block_tables,
        out_kv_indices,
        out_kv_indptr,
        owned_counts,
        staging,
        dcp_rank,
        dcp_world_size,
        topk_tokens,
        runner_block_size,
    )


# ---------------------------------------------------------------------------
# DCP sparse index filter + round-robin localize (sparse PREFILL).
# Two-pass compacting filter: count this rank's owned top-k, then pack the
# owned slots to the front of each region (no -1 holes -- see cp_lse_ag_out_rs).
#
# Decode has no twin here any more: aiter's flydsl_dcp_topk_merge emits this
# rank's owned slots directly, so nothing is left to filter afterwards.
# ---------------------------------------------------------------------------


@triton.jit
def _count_owned_dcp_prefill_kernel(
    dsa_kv_indptr,  # int32 [num_tokens + 1] -- GLOBAL per-token candidate counts
    batch_id_per_q_token,  # int32 [num_tokens]
    topk_indices,  # int32 [num_tokens, NUM_TOPK_TOKENS] -- positions in the request
    out_counts,  # int32 [num_tokens]
    out_metadata_counts,  # int32 [num_tokens], max(out_counts, 1)
    DCP_RANK: tl.constexpr,
    DCP_WORLD: tl.constexpr,
    INTERLEAVE: tl.constexpr,  # cp_kv_cache_interleave_size S (1 = round-robin)
    NUM_TOPK_TOKENS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ti_stride0: tl.int64,
    ti_stride1: tl.constexpr,
):
    """Pass 1 of the compacting DCP filter for sparse PREFILL: how many of the
    global top-k candidates does this rank own, per QUERY TOKEN?

    Differs from the decode twin (`_count_owned_dcp_kernel`) in two ways:
    the row unit is a query token rather than a request (prefill has many query
    tokens per request), and the round-robin owner is derived from each
    candidate's position in its request, which `topk_indices` holds.
    """
    token_id = tl.program_id(0)
    # `-1` marks a CUDAGraph pad token (see token_layout/batch_ids.py): its row
    # owns nothing. `valid_req` must gate the SAME way in pass 2 below, or the
    # counts this pass writes stop describing what that pass writes.
    req_id = tl.load(batch_id_per_q_token + token_id)
    valid_req = req_id >= 0

    count = 0
    for tile_start in range(0, NUM_TOPK_TOKENS, BLOCK_N):
        col_id = tile_start + tl.arange(0, BLOCK_N)
        col_valid = col_id < NUM_TOPK_TOKENS
        indice = tl.load(
            topk_indices + token_id * ti_stride0 + col_id * ti_stride1,
            mask=col_valid,
            other=-1,
        )
        owned = (
            col_valid & valid_req & _dcp_owns(indice, DCP_RANK, DCP_WORLD, INTERLEAVE)
        )
        count += tl.sum(owned.to(tl.int32))

    tl.store(out_counts + token_id, count)
    tl.store(out_metadata_counts + token_id, tl.maximum(count, 1))


@triton.jit
def _compact_filter_dcp_prefill_kernel(
    dsa_kv_indptr,  # int32 [num_tokens + 1] -- GLOBAL per-token candidate counts
    out_kv_indptr,  # int32 [num_tokens + 1] -- COMPACTED offsets (cumsum of pass 1)
    batch_id_per_q_token,  # int32 [num_tokens]
    topk_indices,  # int32 [num_tokens, NUM_TOPK_TOKENS] -- positions in the request
    block_table,  # int32 [num_req, max_num_blocks_per_req] -- logical(global) blocks
    out_kv_indices,  # int32 [>= out_kv_indptr[-1]]
    DCP_RANK: tl.constexpr,
    DCP_WORLD: tl.constexpr,
    INTERLEAVE: tl.constexpr,  # cp_kv_cache_interleave_size S (1 = round-robin)
    PAGE_SIZE: tl.constexpr,  # runner (physical) block size
    NUM_TOPK_TOKENS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ti_stride0: tl.int64,
    ti_stride1: tl.constexpr,
    bt_stride0: tl.int64,
    bt_stride1: tl.constexpr,
):
    """Pass 2 for sparse PREFILL: keep only this rank's owned candidates, map
    them through the interleave-S (virtual-block) layout (`_owned_dcp_slots`),
    and pack them to the front of the token's region.

    Same rationale as the decode twin: no `-1` holes (they break aiter's lse
    path) and compaction is order-preserving so the fp accumulation order is
    deterministic.
    """
    token_id = tl.program_id(0)
    # Pad-token guard, in lockstep with pass 1 (see the note there).
    req_id = tl.load(batch_id_per_q_token + token_id)
    valid_req = req_id >= 0
    out_kv_start = tl.load(out_kv_indptr + token_id)

    written = 0
    for tile_start in range(0, NUM_TOPK_TOKENS, BLOCK_N):
        col_id = tile_start + tl.arange(0, BLOCK_N)
        # Full-width scan; `indice >= 0` is the only validity guard. Must stay in
        # lockstep with pass 1 -- if the two disagree on which candidates are
        # valid, `out_kv_indptr` (built from pass 1's counts) and the writes here
        # go out of sync and rows overwrite each other.
        col_valid = col_id < NUM_TOPK_TOKENS
        indice = tl.load(
            topk_indices + token_id * ti_stride0 + col_id * ti_stride1,
            mask=col_valid,
            other=-1,
        )
        idx_valid, slot = _owned_dcp_slots(
            indice,
            col_valid & valid_req,
            block_table + req_id * bt_stride0,
            bt_stride1,
            DCP_RANK,
            DCP_WORLD,
            INTERLEAVE,
            PAGE_SIZE,
        )

        owned_i32 = idx_valid.to(tl.int32)
        dst = written + tl.cumsum(owned_i32, axis=0) - owned_i32
        tl.store(out_kv_indices + out_kv_start + dst, slot, mask=idx_valid)
        written += tl.sum(owned_i32)

    # Persistent MLA's fast metadata builder does not handle zero-length rows:
    # one empty row can leave that row and several following short rows without
    # valid work descriptors. Reserve one slot for an empty row and point it at
    # a valid dummy cache entry. The attention caller uses the original
    # `owned_counts == 0` to replace this row with the exact softmax identity
    # (O=0, LSE=-inf), so the dummy never contributes to the DCP merge.
    tl.store(out_kv_indices + out_kv_start, 0, mask=written == 0)


@triton.jit
def _scan_dcp_metadata_counts_kernel(Indptr, rows, BLOCK: tl.constexpr):
    """Indptr[1:rows+1] = inclusive prefix sum of the counts stored there, and
    Indptr[0] = 0: one program, BLOCK rows at a time with a running carry."""
    carry = tl.zeros((), dtype=tl.int32)
    for start in range(0, rows, BLOCK):
        row = start + tl.arange(0, BLOCK)
        counts = tl.load(Indptr + row + 1, row < rows, other=0)
        tl.store(Indptr + row + 1, tl.cumsum(counts, axis=0) + carry, row < rows)
        carry += tl.sum(counts, axis=0)
    tl.store(Indptr, 0)


def triton_filter_and_convert_dcp_index_prefill(
    dsa_kv_indptr: torch.Tensor,  # int32 [num_tokens + 1] GLOBAL counts
    batch_id_per_q_token: torch.Tensor,  # int32 [num_tokens]
    topk_indices: torch.Tensor,  # int32 [num_tokens, NUM_TOPK_TOKENS] in-request
    block_table: torch.Tensor,  # int32 [num_req, max_num_blocks_per_req] logical
    dcp_rank: int,
    dcp_world_size: int,
    block_size: int,  # runner (physical) block size == PAGE_SIZE
    out_kv_indptr: torch.Tensor,  # int32 [num_tokens + 1] COMPACTED, written here
    owned_counts: torch.Tensor,  # int32 [>= num_tokens] scratch for pass 1
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 128,
    out: torch.Tensor | None = None,
    cp_kv_cache_interleave_size: int = 1,
):
    """Filter a sparse-PREFILL top-k down to this rank's owned KV slots.

    Prefill has one row per query token, its ``topk_indices`` positions in
    the token's request, as the shared scorer emits them. (The decode path no longer
    needs this at all -- the fused merge emits owned slots directly.) Two passes,
    in-place int32 cumsum, order-preserving compaction, and the same
    layer-scoped buffers are reused (they are sized ``max_num_batched_tokens``,
    which bounds the prefill token count too).
    """
    assert topk_indices.dtype == torch.int32
    assert topk_indices.shape[1] == NUM_TOPK_TOKENS
    assert (
        NUM_TOPK_TOKENS % BLOCK_N == 0
    ), f"NUM_TOPK_TOKENS ({NUM_TOPK_TOKENS}) must be divisible by BLOCK_N ({BLOCK_N})"
    assert 0 <= dcp_rank < dcp_world_size
    assert out is not None, "sparse_kv_indices_buffer (out) is required"

    num_tokens = dsa_kv_indptr.shape[0] - 1

    dsa_kv_indptr_c = dsa_kv_indptr.contiguous()
    batch_id_per_q_token_c = batch_id_per_q_token.contiguous()
    topk_indices_c = topk_indices.contiguous()
    block_table_c = block_table.contiguous()

    ti_stride0, ti_stride1 = topk_indices_c.stride()
    bt_stride0, bt_stride1 = block_table_c.stride()
    grid = (num_tokens,)

    counts = owned_counts[:num_tokens]
    metadata_counts = out_kv_indptr[1 : num_tokens + 1]
    _count_owned_dcp_prefill_kernel[grid](
        dsa_kv_indptr_c,
        batch_id_per_q_token_c,
        topk_indices_c,
        counts,
        metadata_counts,
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        NUM_TOPK_TOKENS,
        BLOCK_N,
        ti_stride0,
        ti_stride1,
    )

    # The count kernel already wrote max(count, 1) into the destination tail,
    # so the scan runs in place and needs no allocation.
    _scan_dcp_metadata_counts_kernel[(1,)](
        out_kv_indptr, num_tokens, BLOCK=2048, num_warps=8
    )

    _compact_filter_dcp_prefill_kernel[grid](
        dsa_kv_indptr_c,
        out_kv_indptr,
        batch_id_per_q_token_c,
        topk_indices_c,
        block_table_c,
        out,
        dcp_rank,
        dcp_world_size,
        cp_kv_cache_interleave_size,
        block_size,
        NUM_TOPK_TOKENS,
        BLOCK_N,
        ti_stride0,
        ti_stride1,
        bt_stride0,
        bt_stride1,
    )
    return out


# ───────────────────────────────── sparse prefill: transfer KV, not q ──
#
# The "q" sparse prefill gathers the group's query heads, attends this rank's
# 1/dcp of the KV and merges the partials by LSE. The "kv" one all-gathers the
# step's KV rows instead -- every prefill request's [0, context_len) from the
# DCP-sharded fp8 cache, rank-major -- and attends this rank's own heads over
# the whole top-k, as without DCP: no LSE, no merge. Each rank receives KV
# rows (576 B a context token) instead of query heads and partial outputs
# (tens of KB a new token).


# "auto" takes "kv" while the step's context stays under
# CONTEXT_BASE + context_per_new_token(heads a rank) * its new tokens: the
# gather grows with the context, "q" with the new tokens. Fitted on
# GLM-5.2-FP8 fp8 KV with a cached prefix + 64 / 1K / 16K new tokens,
# 32K-960K on MI355X (gfx950): k in [48.5, 57) classifies all 18 tp4/dcp4
# points (16 heads a rank), 40 all tp8/dcp8 ones (8 heads a rank); on MI300X
# at tp8/dcp8 the bound is conservative. k follows the heads a rank attends,
# which "kv" pays for: fewer heads, less attention for the gather to save. 16
# or more heads a rank take 52, fewer take 40. A forced "kv" skips it; both
# stay under the cap.
DCP_SPARSE_PREFILL_KV_CONTEXT_BASE = 200 * 1024


def dcp_sparse_prefill_kv_context_per_new_token(local_heads: int) -> int:
    return 52 if local_heads >= 16 else 40


def dcp_sparse_prefill_kv_context_bound(local_heads: int, num_tokens: int) -> int:
    """The most context "auto" takes "kv" for, in a step of ``num_tokens``
    new tokens."""
    return (
        DCP_SPARSE_PREFILL_KV_CONTEXT_BASE
        + dcp_sparse_prefill_kv_context_per_new_token(local_heads) * num_tokens
    )


def dcp_sparse_prefill_mode_env() -> str:
    mode = envs.ATOM_DCP_SPARSE_PREFILL
    if mode not in ("auto", "q", "kv"):
        raise ValueError(f"ATOM_DCP_SPARSE_PREFILL={mode!r}: auto, q or kv")
    return mode


def dcp_sparse_prefill_kv_max_tokens_env() -> int:
    cap = envs.ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS
    if cap < 0:
        raise ValueError(f"ATOM_DCP_SPARSE_PREFILL_KV_MAX_TOKENS={cap}: must be >= 0")
    return cap


def dcp_sparse_prefill_kv_blocker(kv_cache_dtype: str, mla_page_size: int):
    """Why a DCP sparse prefill cannot take "kv" here, or None. It gathers fp8
    cache rows and runs the dcp=1 kernel at page size 1. Plugins keep "q", and
    so does PCP: its reindex rewrites the token order and indptr the "kv"
    layout reads."""
    from atom.distributed.pcp_utils import pcp_is_enabled
    from atom.plugin import is_plugin_mode

    if not kv_cache_dtype.startswith("fp8"):
        return "a non-fp8 KV cache"
    if mla_page_size != 1:
        return f"MLA page size {mla_page_size}"
    if is_plugin_mode():
        return "plugin mode"
    if pcp_is_enabled():
        return "PCP"
    return None


def dcp_sparse_prefill_kv_profile_rows(
    mode: str,
    num_tokens: int,
    local_heads: int,
    max_num_seqs: int,
    block_size: int,
    dcp_world_size: int,
    kv_max_rows: int,
) -> int:
    """The most gathered rows a "kv" step of ``num_tokens`` new tokens can
    take: the cap for a forced "kv"; for "auto", its context bound plus each
    request's padding to whole local blocks."""
    if mode == "kv":
        return kv_max_rows
    requests = min(num_tokens, max_num_seqs)
    return min(
        kv_max_rows,
        dcp_sparse_prefill_kv_context_bound(local_heads, num_tokens)
        + requests * block_size * dcp_world_size,
    )


def dcp_sparse_prefill_kv_scratch_bytes(
    num_tokens: int,
    local_heads: int,
    padded_heads: int,
    kv_lora_rank: int,
    rope_dim: int,
    kv_itemsize: int,
    dcp_world_size: int,
    kv_max_rows: int,
) -> int:
    """What a "kv" sparse prefill adds in one layer at ``kv_max_rows``, for the
    memory profile, whose dummy run skips the attention: this rank's rows, the
    gathered KV, the query padded to the kernel's heads (a copy, when it pads)
    and the per-rank output. The "q" transport's own buffers are not profiled,
    as before this transport existed."""
    d = kv_lora_rank + rope_dim
    local_rows = -(-kv_max_rows // dcp_world_size)
    padded_q = num_tokens * padded_heads * d * kv_itemsize
    return (
        (kv_max_rows + local_rows) * d * kv_itemsize
        + (padded_q if padded_heads > local_heads else 0)
        + num_tokens * padded_heads * kv_lora_rank * 2
    )


@dataclass(frozen=True)
class DcpSparsePrefillKV:
    """This step's "kv" sparse prefill layout: rank ``r``'s rows of request
    ``i`` land at ``r * rows_pad + shard_base[i] + local_index`` of the
    gathered KV."""

    slot_ids: torch.Tensor  # int32 [rows_pad], this rank's rows, padded per request
    shard_base: torch.Tensor  # int32 [num_requests + 1], exclusive cumsum
    rows_pad: int


def dcp_padded_local_lens(
    context_lens, dcp_world_size: int, block_size: int
) -> np.ndarray:
    """Each request's length on one DCP rank padded to whole local blocks: the
    same on every rank, since every rank holds ceil(len / (block_size * dcp))
    blocks of it."""
    context_lens = np.asarray(context_lens, dtype=np.int64)
    return -(-context_lens // (block_size * dcp_world_size)) * block_size


def dcp_sparse_prefill_kv_rows(context_lens, dcp_world_size: int, block_size: int):
    """Rows one rank contributes to a "kv" step."""
    return int(dcp_padded_local_lens(context_lens, dcp_world_size, block_size).sum())


def dcp_sparse_prefill_kv_plan(
    context_lens: np.ndarray,
    block_tables,
    dcp_world_size: int,
    block_size: int,
    max_tokens: int,
    device: torch.device,
) -> DcpSparsePrefillKV | None:
    """The "kv" layout for a prefill step, or None to keep the "q" path.

    Every input is the step's batch, identical on every DCP rank, so every rank
    returns the same choice and gathers the same row count. A request owns
    ``cdiv(context_len, block_size * dcp)`` local blocks on every rank, so its
    padded local length is the same everywhere; padding rows read allocated
    slots and are never selected. Raises if a block table is shorter than its
    context: those blocks already hold the step's KV.
    """
    context_lens = np.asarray(context_lens, dtype=np.int64)
    if len(context_lens) == 0 or len(block_tables) < len(context_lens):
        return None
    padded = dcp_padded_local_lens(context_lens, dcp_world_size, block_size)
    rows_pad = int(padded.sum())
    if rows_pad == 0 or rows_pad * dcp_world_size > max_tokens:
        return None
    # Upload each request's local blocks, not its slots, and expand on GPU: 4 B
    # a local block, so a plan at the default cap (2^20 rows) stays under the
    # pageable-copy cliff (512 KiB) while dcp * block_size >= 8.
    blocks = []
    for i, n in enumerate(padded.tolist()):
        block_ids = np.asarray(block_tables[i], dtype=np.int32)
        if len(block_ids) * block_size < n:
            raise ValueError(f"request {i}: {len(block_ids)} blocks for {n} local rows")
        blocks.append(block_ids[: n // block_size])
    shard_base = np.zeros(len(padded) + 1, dtype=np.int32)
    np.cumsum(padded, out=shard_base[1:])
    block_ids = upload_numpy(np.concatenate(blocks), device)
    offsets = torch.arange(block_size, dtype=torch.int32, device=device)
    return DcpSparsePrefillKV(
        slot_ids=(block_ids[:, None] * block_size + offsets).view(-1),
        shard_base=upload_numpy(shard_base, device),
        rows_pad=rows_pad,
    )


def dcp_gather_sparse_prefill_kv(
    cp_group, kv_cache: torch.Tensor, plan: DcpSparsePrefillKV
) -> torch.Tensor:
    """All-gather the step's KV rows: ``[dcp * rows_pad, 1, d]`` in the cache
    dtype, rank-major. fp8 rows travel as bytes; the gather is a copy."""
    local = dcp_gather_compressed_kv(kv_cache, plan.slot_ids)
    return dcp_all_gather(cp_group, local, 0).unsqueeze(1)


@triton.jit(do_not_specialize=["rows_pad", "out_numel"])
def _dcp_sparse_prefill_kv_index_kernel(
    dsa_kv_indptr,  # int32 [num_tokens + 1], GLOBAL per-token candidate counts
    batch_id_per_q_token,  # int32 [num_tokens]
    topk_indices,  # int32 [num_tokens, NUM_TOPK_TOKENS], positions in the request
    shard_base,  # int32 [num_requests + 1]
    out_kv_indices,  # int32
    rows_pad,
    out_numel,
    DCP_WORLD: tl.constexpr,
    INTERLEAVE: tl.constexpr,
    NUM_TOPK_TOKENS: tl.constexpr,
    BLOCK_N: tl.constexpr,
    ti_stride0: tl.int64,
    ti_stride1: tl.constexpr,
):
    """Each candidate's row in the gathered KV, written where the dcp=1 prefill
    writes its cache slot: the same positions and the same zero for an invalid
    one (negative, or past the request's padded rows), so the attention reads
    the same rows in the same order."""
    token_id = tl.program_id(0)
    col_id = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    req_id = tl.load(batch_id_per_q_token + token_id)
    valid_req = req_id >= 0
    kv_start = tl.load(dsa_kv_indptr + token_id)
    kv_len = tl.load(dsa_kv_indptr + token_id + 1) - kv_start
    indice = tl.load(topk_indices + token_id * ti_stride0 + col_id * ti_stride1)
    base = tl.load(shard_base + req_id, mask=valid_req, other=0)
    end = tl.load(shard_base + req_id + 1, mask=valid_req, other=0)
    owner = (indice // INTERLEAVE) % DCP_WORLD
    local = (indice // (INTERLEAVE * DCP_WORLD)) * INTERLEAVE + indice % INTERLEAVE
    row = owner * rows_pad + base + local
    out_offset = kv_start + col_id
    store_mask = (col_id < kv_len) & (out_offset < out_numel)
    valid = valid_req & store_mask & (indice >= 0) & (base + local < end)
    tl.store(out_kv_indices + out_offset, tl.where(valid, row, 0), mask=store_mask)


def triton_dcp_sparse_prefill_kv_index(
    dsa_kv_indptr: torch.Tensor,
    batch_id_per_q_token: torch.Tensor,
    topk_indices: torch.Tensor,
    plan: DcpSparsePrefillKV,
    dcp_world_size: int,
    out: torch.Tensor,
    NUM_TOPK_TOKENS: int = 2048,
    BLOCK_N: int = 128,
    cp_kv_cache_interleave_size: int = 1,
) -> torch.Tensor:
    """Map a sparse-prefill top-k (positions in each token's request) to rows of
    the gathered KV (``dcp_gather_sparse_prefill_kv``), at the global
    ``dsa_kv_indptr`` offsets: no ownership filter, no compaction."""
    assert topk_indices.dtype == torch.int32
    assert topk_indices.shape[1] == NUM_TOPK_TOKENS
    assert NUM_TOPK_TOKENS % BLOCK_N == 0
    num_tokens = min(
        dsa_kv_indptr.shape[0] - 1,
        batch_id_per_q_token.shape[0],
        topk_indices.shape[0],
    )
    if num_tokens == 0:
        return out
    ti_stride0, ti_stride1 = topk_indices.stride()
    _dcp_sparse_prefill_kv_index_kernel[(num_tokens, NUM_TOPK_TOKENS // BLOCK_N)](
        dsa_kv_indptr,
        batch_id_per_q_token,
        topk_indices,
        plan.shard_base,
        out,
        plan.rows_pad,
        out.numel(),
        dcp_world_size,
        cp_kv_cache_interleave_size,
        NUM_TOPK_TOKENS,
        BLOCK_N,
        ti_stride0,
        ti_stride1,
    )
    return out


def warm_dcp_sparse_prefill_kv_index(
    dcp_world_size: int, interleave: int, num_topk_tokens: int, device
) -> None:
    """Compile the "kv" index kernel with one candidate-free token: dummy runs
    build no plan, so the first live "kv" step would JIT it."""
    zeros = torch.zeros(2, dtype=torch.int32, device=device)
    triton_dcp_sparse_prefill_kv_index(
        zeros,
        zeros[:1],
        torch.zeros(1, num_topk_tokens, dtype=torch.int32, device=device),
        DcpSparsePrefillKV(slot_ids=zeros[:0], shard_base=zeros, rows_pad=0),
        dcp_world_size,
        zeros[:0],
        NUM_TOPK_TOKENS=num_topk_tokens,
        cp_kv_cache_interleave_size=interleave,
    )
