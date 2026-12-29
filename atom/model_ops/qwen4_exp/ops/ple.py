# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""PLE tensor operators: n-gram state/hash, FP8 lookup, gate and convolution."""

import math

import torch
import triton
import triton.language as tl
from aiter.jit.utils.chip_info import get_cu_num


@triton.jit
def _advance_ngram_state_kernel(
    Ids,
    Starts,
    State,
    StateOut,
    In,
    Out,
    Has,
    Context,
    Accepted,
    stride_ids: tl.int64,
    stride_starts: tl.int64,
    stride_state_slot: tl.int64,
    stride_state_col: tl.int64,
    stride_out_slot: tl.int64,
    stride_out_col: tl.int64,
    stride_in: tl.int64,
    stride_out: tl.int64,
    WIDTH: tl.constexpr,
    CAPACITY: tl.constexpr,
    SPEC: tl.constexpr,
    EOS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    j = tl.arange(0, BLOCK)
    start = tl.load(Starts + req * stride_starts)
    end = tl.load(Starts + (req + 1) * stride_starts)
    src = tl.load(In + req * stride_in)
    dst = tl.load(Out + req * stride_out)
    valid = (dst >= 0) & (end > start)
    has = tl.load(Has + req) & (src >= 0)
    acc = tl.load(Accepted + req) if SPEC else 1
    offset = tl.maximum(acc - 1, 0) if SPEC else 0
    past = tl.load(
        State + src * stride_state_slot + (offset + j) * stride_state_col,
        valid & has & (j < WIDTH),
        EOS,
    )
    tl.store(Context + req * WIDTH + j, past, j < WIDTH)
    # Native ATOM (acc >= 1) commits token 0 immediately (start + 1); SGLang
    # deferred commit (acc == 0) retains the pre-verify window from
    # `start - WIDTH` so a full reject (step == -1) loses no history.
    anchor = tl.where(acc == 0, start, start + 1) if SPEC else end
    position = anchor - WIDTH + j
    token = tl.load(
        Ids + position * stride_ids,
        valid & (j < CAPACITY) & (position >= start) & (position < end),
        EOS,
    )
    # Snapshot the whole old window before updating an in-place slot. A short
    # chunk carries its oldest surviving tokens; a long one replaces it all.
    carried = tl.gather(
        past, tl.minimum(tl.maximum(WIDTH + position - start, 0), WIDTH - 1), axis=0
    )
    tl.store(
        StateOut + dst.to(tl.int64) * stride_out_slot + j.to(tl.int64) * stride_out_col,
        tl.where(position >= start, token, carried),
        valid & (j < CAPACITY),
    )


def advance_ngram_state(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    state: torch.Tensor,
    state_indices_in: torch.Tensor,
    state_indices_out: torch.Tensor,
    has_initial_state: torch.Tensor,
    eos_token_id: int,
    history_width: int | None = None,
    num_accepted_tokens: torch.Tensor | None = None,
    state_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read each request's context and commit its actual input tokens on GPU.

    The n-gram window shares PLE/GDN's state slots and fork contract: live
    destinations are unique, and a shared fork source is read-only. Cold or
    padded requests read EOS; empty/padded requests never write state. Even a
    one-token chunk writes a complete destination window.

    When ``state_out`` is given, the updated (or speculative) window is written
    into ``state_out`` while reading history from ``state``.
    """
    requests = state_indices_out.numel()
    out_state = state if state_out is None else state_out
    width = state.shape[1] if history_width is None else history_width
    capacity = out_state.shape[1] if num_accepted_tokens is not None else width
    context = state.new_empty((requests, width))
    if requests and width:
        _advance_ngram_state_kernel[(requests,)](
            input_ids,
            query_start_loc,
            state,
            out_state,
            state_indices_in,
            state_indices_out,
            has_initial_state,
            context,
            num_accepted_tokens,
            input_ids.stride(0),
            query_start_loc.stride(0),
            state.stride(0),
            state.stride(1),
            out_state.stride(0),
            out_state.stride(1),
            state_indices_in.stride(0),
            state_indices_out.stride(0),
            width,
            capacity,
            num_accepted_tokens is not None,
            eos_token_id,
            triton.next_power_of_2(capacity),
            num_warps=1,
        )
    return context


@triton.jit
def _ngram_ids_kernel(
    ids_ptr,
    starts_ptr,
    context_ptr,
    multipliers_ptr,
    sizes_ptr,
    offsets_ptr,
    out_ptr,
    num_tokens,
    num_reqs,
    stride_ids,
    stride_starts,
    stride_context_req,
    stride_context_col,
    NGRAM: tl.constexpr,
    HEADS: tl.constexpr,
    EOS: tl.constexpr,
    BLOCK_TOKENS: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    positions = tl.program_id(0) * BLOCK_TOKENS + tl.arange(0, BLOCK_TOKENS)
    valid = positions < num_tokens
    # upper_bound(starts[1:], position), including zero-length requests and
    # graph padding. Derive positions here instead of casting/indexing several
    # token-sized ATen intermediates on every model step.
    lo = tl.full((BLOCK_TOKENS,), 0, tl.int32)
    hi = tl.full((BLOCK_TOKENS,), num_reqs, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        boundary = tl.load(starts_ptr + (mid + 1) * stride_starts, mid < num_reqs, 0)
        right = positions >= boundary
        active = lo < hi
        hi = tl.where(active & ~right, mid, hi)
        lo = tl.where(active & right, mid + 1, lo)
    requests = tl.minimum(lo, num_reqs - 1)
    local = positions - tl.load(starts_ptr + requests * stride_starts)
    mixed = tl.load(ids_ptr + positions * stride_ids, valid, 0).to(tl.int64)
    mixed *= tl.load(multipliers_ptr)
    live = tl.full((BLOCK_TOKENS,), True, tl.int1)
    heads = tl.arange(0, BLOCK_HEADS)
    for shift in tl.static_range(1, NGRAM):
        from_input = local >= shift
        context_col = tl.minimum(tl.maximum(NGRAM - 1 + local - shift, 0), NGRAM - 2)
        history = tl.load(
            ids_ptr + (positions - shift) * stride_ids,
            valid & from_input,
            0,
        ).to(tl.int64)
        context = tl.load(
            context_ptr
            + requests * stride_context_req
            + context_col * stride_context_col,
            valid & ~from_input,
            0,
        ).to(tl.int64)
        previous = tl.where(from_input, history, context)
        live &= previous != EOS
        previous = tl.where(live, previous, EOS)
        # Keep signed int64 wraparound/XOR and PyTorch's nonnegative remainder.
        # Triton's signed % truncates toward zero, unlike torch.remainder.
        mixed ^= previous * tl.load(multipliers_ptr + shift)
        head_index = (shift - 1) * HEADS + heads
        size = tl.load(sizes_ptr + head_index, heads < HEADS, 1)
        offset = tl.load(offsets_ptr + head_index, heads < HEADS, 0)
        remainder = mixed[:, None] % size[None, :]
        remainder = tl.where(remainder < 0, remainder + size[None, :], remainder)
        tl.store(
            out_ptr + positions[:, None] * ((NGRAM - 1) * HEADS) + head_index[None, :],
            remainder + offset[None, :],
            valid[:, None] & (heads[None, :] < HEADS),
        )


def compute_ngram_ids(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_multipliers: torch.Tensor,
    ngram_heads_vocab_sizes: torch.Tensor,
    ngram_heads_offsets: torch.Tensor,
    ngram_size: int,
    heads_per_ngram: int,
    eos_token_id: int,
) -> torch.Tensor:
    """Hash flat tokens with per-request history and EOS boundaries."""
    ngram_heads = (ngram_size - 1) * heads_per_ngram
    input_ids = input_ids.reshape(-1)
    num_tokens = input_ids.numel()
    num_reqs = query_start_loc.numel() - 1
    if query_start_loc.ndim != 1 or num_reqs < 0:
        raise ValueError(
            "PLE query_start_loc must include at least the initial boundary"
        )
    if ngram_context.shape != (num_reqs, ngram_size - 1):
        raise ValueError("PLE ngram_context must be [requests, ngram_size - 1]")
    out = torch.empty(
        (num_tokens, ngram_heads), dtype=torch.int64, device=input_ids.device
    )
    if not num_tokens:
        return out
    if num_reqs == 0:
        raise ValueError("PLE nonempty tokens require at least one request")
    _ngram_ids_kernel[(triton.cdiv(num_tokens, 32),)](
        input_ids,
        query_start_loc,
        ngram_context,
        layer_multipliers,
        ngram_heads_vocab_sizes,
        ngram_heads_offsets,
        out,
        num_tokens,
        num_reqs,
        input_ids.stride(0),
        query_start_loc.stride(0),
        ngram_context.stride(0),
        ngram_context.stride(1),
        NGRAM=ngram_size,
        HEADS=heads_per_ngram,
        EOS=eos_token_id,
        BLOCK_TOKENS=32,
        BLOCK_HEADS=triton.next_power_of_2(heads_per_ngram),
        num_warps=4,
    )
    return out


@triton.jit
def _fp8_embedding_kernel(
    Ids,
    Weight,
    Scale,
    Output,
    START: tl.constexpr,
    END: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    token = tl.load(Ids + row)
    cols = tl.arange(0, BLOCK)
    valid = (token >= START) & (token < END) & (cols < DIM)
    weight = tl.load(Weight + (token.to(tl.int64) - START) * DIM + cols, valid, 0.0)
    dtype = Output.dtype.element_ty
    scale = tl.load(Scale).to(dtype).to(tl.float32)
    values = weight.to(dtype).to(tl.float32) * scale
    tl.store(Output + row * DIM + cols, values, cols < DIM)


def fp8_embedding_lookup(
    ids: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    vocab_start_idx: int,
    vocab_end_idx: int,
    output_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize selected rows of a local FP8 shard; other shards yield zero."""
    dim = weight.shape[1]
    output = torch.empty((ids.numel(), dim), dtype=output_dtype, device=ids.device)
    if ids.numel() == 0:
        return output
    _fp8_embedding_kernel[(ids.numel(),)](
        ids,
        weight,
        scale,
        output,
        vocab_start_idx,
        vocab_end_idx,
        dim,
        triton.next_power_of_2(dim),
    )
    return output


@triton.jit
def _sharded_table_lookup_kernel(
    Ids,
    Bases,
    Scale,
    Output,
    num_ids,
    START,
    END,
    SHARD_ROWS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_R: tl.constexpr,
    FP8: tl.constexpr,
    FNUZ: tl.constexpr,
):
    """Gather rows of a table held as shards; `Bases[s]` is the address (host
    over UVA, or HBM) of global row `s * SHARD_ROWS`. Rows outside
    `[START, END)` are zeros. The grid is persistent: over the bus the cost is
    latency, and fewer programs keep more address translations warm."""
    cols = tl.arange(0, BLOCK_D)
    in_row = cols < DIM
    out_dtype = Output.dtype.element_ty
    if FP8:
        row_dtype = tl.float8e4b8 if FNUZ else tl.float8e4nv
        scale = tl.load(Scale).to(out_dtype).to(tl.float32)
    else:
        row_dtype = out_dtype
    for first in tl.range(
        tl.program_id(0) * BLOCK_R, num_ids, tl.num_programs(0) * BLOCK_R
    ):
        rows = first + tl.arange(0, BLOCK_R)
        valid = rows < num_ids
        token = tl.load(Ids + rows, mask=valid, other=-1).to(tl.int64)
        owned = valid & (token >= START) & (token < END)
        token = tl.where(owned, token, 0)
        shard = token // SHARD_ROWS
        base = tl.load(Bases + shard, mask=owned, other=0)
        src = base.to(tl.pointer_type(row_dtype))
        offsets = (token - shard * SHARD_ROWS)[:, None] * DIM + cols[None, :]
        values = tl.load(
            src[:, None] + offsets, mask=owned[:, None] & in_row[None, :], other=0.0
        )
        if FP8:
            values = values.to(out_dtype).to(tl.float32) * scale
        tl.store(
            Output + rows.to(tl.int64)[:, None] * DIM + cols[None, :],
            values,
            mask=valid[:, None] & in_row[None, :],
        )


def sharded_table_lookup(
    ids: torch.Tensor,
    bases: torch.Tensor,
    scale: torch.Tensor | None,
    vocab_start_idx: int,
    vocab_end_idx: int,
    shard_rows: int,
    dim: int,
    output_dtype: torch.dtype,
    table_dtype: torch.dtype,
) -> torch.Tensor:
    """Rows `ids` of a sharded table, `[N, dim]`. With `scale` the rows are FP8
    E4M3 (FN or FNUZ, per `table_dtype`), dequantized like
    `fp8_embedding_lookup`; otherwise they are copied as they are."""
    ids = ids.reshape(-1)
    output = torch.empty((ids.numel(), dim), dtype=output_dtype, device=ids.device)
    if ids.numel() == 0:
        return output
    units = get_cu_num()
    # Rows per program: one per compute unit while the batch is small, then
    # up to 16.
    block_rows = min(16, triton.next_power_of_2(triton.cdiv(ids.numel(), units)))
    grid = min(triton.cdiv(ids.numel(), block_rows), 4 * units)
    _sharded_table_lookup_kernel[(grid,)](
        ids,
        bases,
        bases if scale is None else scale,
        output,
        ids.numel(),
        vocab_start_idx,
        vocab_end_idx,
        shard_rows,
        dim,
        triton.next_power_of_2(dim),
        block_rows,
        scale is not None,
        table_dtype == torch.float8_e4m3fnuz,
    )
    return output


@triton.jit
def _ple_gate_kernel(
    key_ptr,
    query_ptr,
    value_ptr,
    out_ptr,
    stride_key_token,
    stride_key_head,
    stride_query_token,
    stride_query_head,
    stride_value_token,
    HC: tl.constexpr,
    HIDDEN: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    token, head = tl.program_id(0), tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    mask = cols < HIDDEN
    dtype = key_ptr.dtype.element_ty
    key = tl.load(
        key_ptr + token * stride_key_token + head * stride_key_head + cols, mask, 0
    ).to(tl.float32)
    query = tl.load(
        query_ptr + token * stride_query_token + head * stride_query_head + cols,
        mask,
        0,
    ).to(tl.float32)
    # Every eager BF16 result is a rounding boundary, including the product
    # before the reduction. Keeping only the final cast changes PLE's gate.
    product = (key * query).to(dtype).to(tl.float32)
    score = tl.sum(product, 0).to(dtype).to(tl.float32)
    score = (score / SCALE).to(dtype).to(tl.float32)
    magnitude = (
        tl.maximum(tl.abs(score), 1e-6, propagate_nan=tl.PropagateNan.ALL)
        .to(dtype)
        .to(tl.float32)
    )
    root = tl.sqrt(magnitude).to(dtype).to(tl.float32)
    sign = tl.where(score > 0, 1.0, tl.where(score < 0, -1.0, 0.0))
    gate = tl.sigmoid(sign * root).to(dtype).to(tl.float32)
    value = tl.load(value_ptr + token * stride_value_token + cols, mask, 0).to(
        tl.float32
    )
    tl.store(out_ptr + (token * HC + head) * HIDDEN + cols, gate * value, mask)


def ple_gate(
    key: torch.Tensor, query: torch.Tensor, value: torch.Tensor
) -> torch.Tensor:
    """sigmoid(signed_sqrt(sum(key * query) / sqrt(H))) * value, per HC stream.

    Key and query are already Gemma-normalized. Reuse that shared norm, but
    fuse the PLE-specific reduction and gate without token-sized temporaries.
    """
    if key.ndim != 3 or query.shape != key.shape:
        raise ValueError("PLE gate expects matching [tokens, hc, hidden] key/query")
    tokens, hc, hidden = key.shape
    if value.shape != (tokens, hidden):
        raise ValueError("PLE gate value must be [tokens, hidden]")
    if any(x.stride(-1) != 1 for x in (key, query, value)):
        raise ValueError("PLE gate requires contiguous hidden dimensions")
    if key.dtype != query.dtype or key.dtype != value.dtype:
        raise ValueError("PLE gate inputs must have the same dtype")
    out = key.new_empty(key.shape)
    if tokens:
        _ple_gate_kernel[(tokens, hc)](
            key,
            query,
            value,
            out,
            key.stride(0),
            key.stride(1),
            query.stride(0),
            query.stride(1),
            value.stride(0),
            HC=hc,
            HIDDEN=hidden,
            SCALE=math.sqrt(hidden),
            BLOCK=triton.next_power_of_2(hidden),
            num_warps=4,
            enable_fp_fusion=False,
        )
    return out


# Keep Triton's bounded singleton/alignment variants for the request search.
@triton.jit
def _conv(
    X,
    W,
    S,
    Starts,
    In,
    Out,
    Has,
    Y,
    Accepted,
    C: tl.constexpr,
    K: tl.constexpr,
    D: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    SPEC: tl.constexpr,
    R,
    B: tl.constexpr,
):
    token = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    # upper_bound on cu_seqlens: zero-length/padded requests are skipped.
    lo, hi = 0, R
    while lo < hi:
        mid = (lo + hi) // 2
        end = tl.load(Starts + mid + 1)
        before_end = token < end
        hi = tl.where(before_end, mid, hi)
        lo = tl.where(before_end, lo, mid + 1)
    req = lo
    valid_req = req < R
    start = tl.load(Starts + req, valid_req, 0)
    src = tl.load(In + req * IS, valid_req, -1)
    dst = tl.load(Out + req * OS, valid_req, -1)
    offset = tl.maximum(tl.load(Accepted + req, valid_req, 1) - 1, 0) if SPEC else 0
    has = tl.load(Has + req, valid_req, False) & (src >= 0)
    valid = valid_req & (dst >= 0) & (c < C)
    value = tl.full((B,), 0, tl.float32)
    for tap in tl.static_range(K):
        pos = token - (K - 1 - tap) * D
        x = tl.load(X + pos * C + c, valid & (pos >= start), 0).to(tl.float32)
        s_pos = (K - 1) * D + pos - start
        s = tl.load(
            S + src * SS0 + c * SS1 + offset + s_pos,
            valid & has & (pos < start) & (s_pos >= 0),
            0,
        ).to(tl.float32)
        w = tl.load(W + c * K + tap, c < C, 0).to(tl.float32)
        value += tl.where(pos >= start, x, s) * w
    # torch conv rounds to input dtype before the SiLU activation.
    value = value.to(Y.dtype.element_ty).to(tl.float32)
    value = value * tl.sigmoid(value)
    tl.store(Y + token * C + c, tl.where(valid, value, 0), c < C)


@triton.jit
def _update(
    X,
    S,
    SOut,
    Starts,
    In,
    Out,
    Has,
    Accepted,
    C: tl.constexpr,
    L: tl.constexpr,
    CAPACITY: tl.constexpr,
    SS0: tl.constexpr,
    SS1: tl.constexpr,
    OS0: tl.constexpr,
    OS1: tl.constexpr,
    IS: tl.constexpr,
    OS: tl.constexpr,
    SPEC: tl.constexpr,
    B: tl.constexpr,
    BL: tl.constexpr,
):
    req = tl.program_id(0)
    c = tl.program_id(1) * B + tl.arange(0, B)
    j = tl.arange(0, BL)
    start, end = tl.load(Starts + req), tl.load(Starts + req + 1)
    src, dst = tl.load(In + req * IS), tl.load(Out + req * OS)
    acc = tl.load(Accepted + req) if SPEC else 1
    offset = tl.maximum(acc - 1, 0) if SPEC else 0
    has = tl.load(Has + req) & (src >= 0)
    valid = (dst >= 0) & (end > start) & (c[:, None] < C) & (j[None, :] < CAPACITY)
    anchor = tl.where(acc == 0, start, start + 1) if SPEC else end
    pos = anchor - L + j[None, :]
    x = tl.load(X + pos * C + c[:, None], valid & (pos >= start) & (pos < end), 0)
    old_pos = L + pos - start
    old = tl.load(
        S + src * SS0 + c[:, None] * SS1 + offset + old_pos,
        valid & has & (pos < start) & (old_pos >= 0),
        0,
    )
    # Each program owns whole histories for its channels: all old entries
    # are loaded before stores, including when src == dst.
    value = tl.where(pos >= start, x, old)
    tl.store(
        SOut
        + dst.to(tl.int64) * OS0
        + c[:, None].to(tl.int64) * OS1
        + j[None, :].to(tl.int64),
        value,
        valid,
    )


def dilated_causal_conv1d(
    inputs: torch.Tensor,
    weight: torch.Tensor,
    state: torch.Tensor,
    query_start_loc: torch.Tensor,
    state_indices_in: torch.Tensor,
    state_indices_out: torch.Tensor,
    has_initial_state: torch.Tensor,
    dilation: int,
    num_accepted_tokens: torch.Tensor | None = None,
    state_out: torch.Tensor | None = None,
) -> torch.Tensor:
    """SiLU(conv(inputs)), updating only valid, nonempty destination slots.

    inputs: [tokens, channels]; weight: [channels, kernel]; state:
    [slots, channels, history]. Destination slots must be unique among real
    requests; a source shared by forks must not also be a destination.
    Negative slots are graph padding. Workspace is O(tokens * channels), not
    O(requests * longest_request * channels). Separate output and state kernels
    ensure every token reads the old history before any in-place update.
    """
    channels, kernel = weight.shape
    history = (kernel - 1) * dilation
    out_state = state if state_out is None else state_out
    capacity = out_state.shape[2] if num_accepted_tokens is not None else history
    requests = state_indices_out.numel()
    if inputs.ndim != 2 or inputs.shape[1] != channels or dilation < 1:
        raise ValueError("invalid dilated convolution input geometry")
    if state.shape[1] != channels or state.shape[2] < history or state.stride(2) != 1:
        raise ValueError("state must contain a contiguous history per channel")
    if (
        out_state.shape[1] != channels
        or out_state.shape[2] < capacity
        or out_state.stride(2) != 1
    ):
        raise ValueError("state_out must contain a contiguous window per channel")
    if query_start_loc.numel() != requests + 1:
        raise ValueError("query_start_loc must have requests + 1 entries")
    inputs, weight = inputs.contiguous(), weight.contiguous()
    output = torch.empty_like(inputs)
    if inputs.shape[0] == 0:
        return output
    _conv[(inputs.shape[0], triton.cdiv(channels, 128))](
        inputs,
        weight,
        state,
        query_start_loc,
        state_indices_in,
        state_indices_out,
        has_initial_state,
        output,
        num_accepted_tokens,
        channels,
        kernel,
        dilation,
        state.stride(0),
        state.stride(1),
        state_indices_in.stride(0),
        state_indices_out.stride(0),
        num_accepted_tokens is not None,
        requests,
        128,
        enable_fp_fusion=False,
    )
    if history and requests:
        _update[(requests, triton.cdiv(channels, 32))](
            inputs,
            state,
            out_state,
            query_start_loc,
            state_indices_in,
            state_indices_out,
            has_initial_state,
            num_accepted_tokens,
            channels,
            history,
            capacity,
            state.stride(0),
            state.stride(1),
            out_state.stride(0),
            out_state.stride(1),
            state_indices_in.stride(0),
            state_indices_out.stride(0),
            num_accepted_tokens is not None,
            32,
            triton.next_power_of_2(capacity),
        )
    return output


@triton.jit
def _write_ple_checkpoints_kernel(
    ids,
    normalized,
    ngram,
    conv,
    starts,
    rows,
    slots,
    offsets,
    ids_stride,
    norm_stride_token,
    norm_stride_channel,
    ngram_stride_slot,
    ngram_stride_pos,
    conv_stride_slot,
    conv_stride_channel,
    conv_stride_pos,
    CHANNELS: tl.constexpr,
    NGRAM: tl.constexpr,
    HISTORY: tl.constexpr,
    BLOCK: tl.constexpr,
    WINDOW: tl.constexpr,
):
    target = tl.program_id(0)
    channel_block = tl.program_id(1)
    row = tl.load(rows + target)
    slot = tl.load(slots + target)
    off = tl.load(offsets + target)
    if row < 0 or slot < 0 or off < NGRAM or off < HISTORY:
        return
    end = tl.load(starts + row) + off
    if channel_block == 0:
        positions = tl.arange(0, WINDOW)
        tokens = tl.load(
            ids + (end - NGRAM + positions) * ids_stride, positions < NGRAM, 0
        )
        tl.store(
            ngram + slot * ngram_stride_slot + positions * ngram_stride_pos,
            tokens,
            positions < NGRAM,
        )
    channels = channel_block * BLOCK + tl.arange(0, BLOCK)
    history = tl.arange(0, WINDOW)
    values = tl.load(
        normalized
        + (end - HISTORY + history[None, :]) * norm_stride_token
        + channels[:, None] * norm_stride_channel,
        (channels[:, None] < CHANNELS) & (history[None, :] < HISTORY),
        0,
    )
    tl.store(
        conv
        + slot * conv_stride_slot
        + channels[:, None] * conv_stride_channel
        + history[None, :] * conv_stride_pos,
        values,
        (channels[:, None] < CHANNELS) & (history[None, :] < HISTORY),
    )


def write_ple_checkpoint_windows(
    input_ids: torch.Tensor,
    normalized: torch.Tensor,
    ngram_state: torch.Tensor,
    conv_state: torch.Tensor,
    query_start_loc: torch.Tensor,
    rows: torch.Tensor,
    slots: torch.Tensor,
    offs: torch.Tensor,
    *,
    history_width: int,
    conv_state_len: int,
) -> None:
    """Store both PLE windows a forward ending at each target would leave.

    A target is `(row, slot, off)`: the state checkpoint at token `off` of
    batch row `row`'s slice of this step, filed in state slot `slot`, the same
    triples the GDN state checkpoints of the step are written from. The
    n-gram window is the `history_width` token ids before the target and the
    convolution window the `conv_state_len` rows of the convolution input
    (`normalized`) before it. Both land oldest first at positions
    `[0, width)` of the slot, where `advance_ngram_state` and
    `dilated_causal_conv1d` read a resumed prefill's history.

    Both windows are sliced out of this step's tokens, so every target needs
    `max(history_width, conv_state_len)` tokens of its row before it; the
    scheduler only reserves such positions (`midstep_min_offset`).
    """
    width = int(history_width)
    history = int(conv_state_len)
    if normalized.ndim != 2 or normalized.shape[1] != conv_state.shape[1]:
        raise ValueError("PLE checkpoint convolution width mismatch")
    if width <= 0 or history <= 0 or max(width, history) > 64:
        raise ValueError("PLE checkpoint history must fit one prefix block")
    if ngram_state.shape[1] < width or conv_state.shape[2] < history:
        raise ValueError("PLE checkpoint pool is narrower than model history")
    if rows.numel() == 0:
        return
    ids = input_ids.reshape(-1)
    _write_ple_checkpoints_kernel[(rows.numel(), triton.cdiv(normalized.shape[1], 32))](
        ids,
        normalized,
        ngram_state,
        conv_state,
        query_start_loc,
        rows,
        slots,
        offs,
        ids.stride(0),
        normalized.stride(0),
        normalized.stride(1),
        ngram_state.stride(0),
        ngram_state.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        normalized.shape[1],
        width,
        history,
        32,
        triton.next_power_of_2(max(width, history)),
    )


@triton.jit
def _commit_ple_spec_state_kernel(
    src_ngram,
    src_conv,
    dst_ngram,
    dst_conv,
    src_slots,
    dst_slots,
    steps,
    src_num_slots: tl.int64,
    dst_num_slots: tl.int64,
    src_stride: tl.int64,
    dst_stride: tl.int64,
    step_stride: tl.int64,
    src_ngram_stride_slot: tl.int64,
    src_ngram_stride_col: tl.int64,
    dst_ngram_stride_slot: tl.int64,
    dst_ngram_stride_col: tl.int64,
    src_conv_stride_slot: tl.int64,
    src_conv_stride_channel: tl.int64,
    src_conv_stride_pos: tl.int64,
    dst_conv_stride_slot: tl.int64,
    dst_conv_stride_channel: tl.int64,
    dst_conv_stride_pos: tl.int64,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    NGRAM_CAP: tl.constexpr,
    HISTORY: tl.constexpr,
    CONV_CAP: tl.constexpr,
    ALLOW_FULL_REJECT: tl.constexpr,
    INPLACE: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_CONV: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    channel_block = tl.program_id(1)
    src = tl.load(src_slots + req * src_stride).to(tl.int64)
    dst = tl.load(dst_slots + req * dst_stride).to(tl.int64)
    step = tl.load(steps + req * step_stride).to(tl.int64)
    if src < 0 or dst < 0 or src >= src_num_slots or dst >= dst_num_slots:
        return
    if ALLOW_FULL_REJECT:
        if step < -1:
            return
    else:
        if step < 0:
            return
    shift = step + 1
    if INPLACE and src == dst and shift == 0:
        return
    if channel_block == 0 and WIDTH > 0 and shift + WIDTH <= NGRAM_CAP:
        j = tl.arange(0, BLOCK_NGRAM).to(tl.int64)
        mask = j < WIDTH
        vals = tl.load(
            src_ngram
            + src * src_ngram_stride_slot
            + (shift + j) * src_ngram_stride_col,
            mask=mask,
            other=0,
        )
        tl.store(
            dst_ngram + dst * dst_ngram_stride_slot + j * dst_ngram_stride_col,
            vals,
            mask=mask,
        )
    if HISTORY > 0 and shift + HISTORY <= CONV_CAP:
        c = (channel_block * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        h = tl.arange(0, BLOCK_CONV).to(tl.int64)
        mask = (c[:, None] < CHANNELS) & (h[None, :] < HISTORY)
        vals = tl.load(
            src_conv
            + src * src_conv_stride_slot
            + c[:, None] * src_conv_stride_channel
            + (shift + h[None, :]) * src_conv_stride_pos,
            mask=mask,
            other=0,
        )
        tl.store(
            dst_conv
            + dst * dst_conv_stride_slot
            + c[:, None] * dst_conv_stride_channel
            + h[None, :] * dst_conv_stride_pos,
            vals,
            mask=mask,
        )


def commit_ple_spec_state(
    ngram_state: torch.Tensor,
    conv_state: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    step_indices: torch.Tensor,
    *,
    history_width: int,
    conv_state_len: int,
    allow_full_reject: bool = True,
    dst_ngram_state: torch.Tensor | None = None,
    dst_conv_state: torch.Tensor | None = None,
) -> None:
    """Shift or snapshot accepted speculative PLE windows into `[0, width)`.

    During deferred-commit TARGET_VERIFY (`num_accepted_tokens=zeros`),
    `advance_ngram_state` and `dilated_causal_conv1d` read the committed window
    from `[0, width)` and write `width + draft_token_num` columns into the
    speculative buffer: the pre-verify window at `[0, width)` followed by every
    candidate token at `[width, width + draft_token_num)`.

    After verify resolves `step_indices` (`-1` for 0 accepted / full reject,
    `0 .. draft_token_num - 1` for `1 .. draft_token_num` accepted), columns
    `[step + 1, step + 1 + width)` hold the exact history after `step + 1`
    accepted tokens and are written to `[0, width)` of `dst_ngram_state` /
    `dst_conv_state` (defaulting to in-place `ngram_state` / `conv_state`).
    """
    n = int(src_slots.numel())
    if n == 0:
        return
    dst_ngram = ngram_state if dst_ngram_state is None else dst_ngram_state
    dst_conv = conv_state if dst_conv_state is None else dst_conv_state
    if (
        ngram_state.ndim != 2
        or conv_state.ndim != 3
        or dst_ngram.ndim != 2
        or dst_conv.ndim != 3
    ):
        raise ValueError("PLE state tensors must be 2D ngram and 3D conv")
    if ngram_state.shape[0] != conv_state.shape[0]:
        raise ValueError("PLE ngram and conv pools must have matching slot counts")
    if dst_ngram.shape[0] != dst_conv.shape[0]:
        raise ValueError("PLE destination pools must have matching slot counts")
    if conv_state.shape[1] != dst_conv.shape[1]:
        raise ValueError("PLE source and destination conv channels must match")
    width = int(history_width)
    history = int(conv_state_len)
    ngram_cap = int(ngram_state.shape[1])
    conv_cap = int(conv_state.shape[2])
    if ngram_cap < width or conv_cap < history:
        raise ValueError("PLE state pool is narrower than model history")
    if dst_ngram.shape[1] < width or dst_conv.shape[2] < history:
        raise ValueError("PLE destination pool is narrower than model history")
    if width <= 0 and history <= 0:
        return
    channels = int(conv_state.shape[1])
    inplace = (
        dst_ngram.data_ptr() == ngram_state.data_ptr()
        and dst_conv.data_ptr() == conv_state.data_ptr()
    )
    grid = (n, max(triton.cdiv(channels, 32), 1))
    _commit_ple_spec_state_kernel[grid](
        ngram_state,
        conv_state,
        dst_ngram,
        dst_conv,
        src_slots,
        dst_slots,
        step_indices,
        int(ngram_state.shape[0]),
        int(dst_ngram.shape[0]),
        src_slots.stride(0),
        dst_slots.stride(0),
        step_indices.stride(0),
        ngram_state.stride(0),
        ngram_state.stride(1),
        dst_ngram.stride(0),
        dst_ngram.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        dst_conv.stride(0),
        dst_conv.stride(1),
        dst_conv.stride(2),
        CHANNELS=channels,
        WIDTH=width,
        NGRAM_CAP=ngram_cap,
        HISTORY=history,
        CONV_CAP=conv_cap,
        ALLOW_FULL_REJECT=allow_full_reject,
        INPLACE=inplace,
        BLOCK_C=32,
        BLOCK_NGRAM=triton.next_power_of_2(max(width, 1)),
        BLOCK_CONV=triton.next_power_of_2(max(history, 1)),
    )


@triton.jit
def _copy_ple_state_slots_kernel(
    ngram,
    conv,
    src_slots,
    dst_slots,
    track_mask,
    num_slots: tl.int64,
    src_stride: tl.int64,
    dst_stride: tl.int64,
    mask_stride: tl.int64,
    ngram_stride_slot: tl.int64,
    ngram_stride_col: tl.int64,
    conv_stride_slot: tl.int64,
    conv_stride_channel: tl.int64,
    conv_stride_pos: tl.int64,
    HAS_MASK: tl.constexpr,
    CHANNELS: tl.constexpr,
    WIDTH: tl.constexpr,
    HISTORY: tl.constexpr,
    BLOCK_C: tl.constexpr,
    BLOCK_NGRAM: tl.constexpr,
    BLOCK_CONV: tl.constexpr,
):
    req = tl.program_id(0).to(tl.int64)
    channel_block = tl.program_id(1)
    if HAS_MASK:
        keep = tl.load(track_mask + req * mask_stride)
        if keep == 0:
            return
    src = tl.load(src_slots + req * src_stride).to(tl.int64)
    dst = tl.load(dst_slots + req * dst_stride).to(tl.int64)
    if src < 0 or dst < 0 or src >= num_slots or dst >= num_slots or src == dst:
        return
    if channel_block == 0 and WIDTH > 0:
        j = tl.arange(0, BLOCK_NGRAM).to(tl.int64)
        m = j < WIDTH
        vals = tl.load(
            ngram + src * ngram_stride_slot + j * ngram_stride_col,
            mask=m,
            other=0,
        )
        tl.store(
            ngram + dst * ngram_stride_slot + j * ngram_stride_col,
            vals,
            mask=m,
        )
    if HISTORY > 0:
        c = (channel_block * BLOCK_C + tl.arange(0, BLOCK_C)).to(tl.int64)
        h = tl.arange(0, BLOCK_CONV).to(tl.int64)
        m = (c[:, None] < CHANNELS) & (h[None, :] < HISTORY)
        vals = tl.load(
            conv
            + src * conv_stride_slot
            + c[:, None] * conv_stride_channel
            + h[None, :] * conv_stride_pos,
            mask=m,
            other=0,
        )
        tl.store(
            conv
            + dst * conv_stride_slot
            + c[:, None] * conv_stride_channel
            + h[None, :] * conv_stride_pos,
            vals,
            mask=m,
        )


def copy_ple_state_slots(
    ngram_state: torch.Tensor,
    conv_state: torch.Tensor,
    src_slots: torch.Tensor,
    dst_slots: torch.Tensor,
    track_mask: torch.Tensor | None = None,
    num_reqs: int | None = None,
) -> None:
    """Copy committed PLE windows for masked rows without host sync.

    Used at decode radix-tracking boundaries (eager decode and post-replay
    decode CUDA-graph epilogue) so tracked slots hold the exact PLE windows
    beside GDN's conv/SSM snapshot. Negative / out-of-range slots (CUDA-graph
    padding sentinels) are skipped safely on device.
    """
    n = int(src_slots.shape[0]) if num_reqs is None else int(num_reqs)
    if n <= 0:
        return
    if ngram_state.ndim != 2 or conv_state.ndim != 3:
        raise ValueError("PLE state tensors must be 2D ngram and 3D conv")
    if ngram_state.shape[0] != conv_state.shape[0]:
        raise ValueError("PLE ngram and conv pools must have matching slot counts")
    channels = int(conv_state.shape[1])
    width = int(ngram_state.shape[1])
    history = int(conv_state.shape[2])
    if width <= 0 and history <= 0:
        return
    has_mask = track_mask is not None
    mask_tensor = track_mask if has_mask else src_slots
    grid = (n, max(triton.cdiv(channels, 32), 1))
    _copy_ple_state_slots_kernel[grid](
        ngram_state,
        conv_state,
        src_slots,
        dst_slots,
        mask_tensor,
        int(ngram_state.shape[0]),
        src_slots.stride(0),
        dst_slots.stride(0),
        mask_tensor.stride(0),
        ngram_state.stride(0),
        ngram_state.stride(1),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        HAS_MASK=has_mask,
        CHANNELS=channels,
        WIDTH=width,
        HISTORY=history,
        BLOCK_C=32,
        BLOCK_NGRAM=triton.next_power_of_2(max(width, 1)),
        BLOCK_CONV=triton.next_power_of_2(max(history, 1)),
    )
