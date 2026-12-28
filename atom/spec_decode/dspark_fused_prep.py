# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The window-ring DSpark draft's per-step prep in a few launches.

At small batch the released Kimi-K3.1 draft's per-step bookkeeping ran as
chains of tiny torch launches on an otherwise idle GPU; the host runs a step
ahead, so their GPU time is the cost:

* the block pass's ring metadata (`KimiK3DSparkGQASWA.prepare_ring_block`):
  the block rows' ring slots, their tags' clear, each request's tagged window
  start and each block row's ring page table and key count. About 50 launches
  at one request; one here, one program a request;
* the context rows' tag write (`DraftRingKvBuilder.write_context`): one;
* K and V's saturation to the fp8 range before each draft layer's cache
  write: one a layer instead of two.

Integer arithmetic and a clamp: every value written is the torch chain's
(`tests/dspark_ring_reference.py`) bit for bit, a NaN's payload aside
(`tests/gpu/test_dspark_fused_prep.py`).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _floor_mod(x, m):
    # torch.remainder's sign, whatever `%` lowers to
    r = x % m
    return tl.where(r < 0, r + m, r)


@triton.jit
def _floor_div(x, m):
    # torch.div(rounding_mode="floor") for m > 0
    return (x - _floor_mod(x, m)) // m


@triton.jit(do_not_specialize=["scheduled_bs", "dump"])
def _ring_block_kernel(
    row_slots_ptr,  # [bs] state slot, -1 for none
    anchor_ptr,  # [bs] each request's last context position
    pos_ptr,  # [bs, T] block positions
    slots_ptr,  # [bs, T] int64 out: the block rows' ring slots
    tag_ptr,  # int32 tag store: [state slots, R], then the dump element
    tables_ptr,  # [>= bs * T, NCOL] int32 out
    lens_ptr,  # [>= bs * T] int32 out
    scheduled_bs,
    dump,
    T: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    E: tl.constexpr,
    PAGES: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """One request of `ring_block_slots`, the tag clear, `ring_window_avail`
    and `fill_ring_rows`, value for value."""
    b = tl.program_id(0)
    a = tl.load(anchor_ptr + b).to(tl.int64)
    t = tl.arange(0, BLOCK_T)
    pos = tl.load(pos_ptr + b * T + t, mask=t < T, other=0).to(tl.int64)
    ring_block_request(
        b,
        a,
        pos,
        row_slots_ptr,
        slots_ptr,
        tag_ptr,
        tables_ptr,
        lens_ptr,
        scheduled_bs,
        dump,
        T,
        R,
        W,
        E,
        PAGES,
        NCOL,
        BLOCK_T,
        BLOCK_W,
        BLOCK_C,
    )


@triton.jit
def ring_block_request(
    b,
    a,
    pos,
    row_slots_ptr,
    slots_ptr,
    tag_ptr,
    tables_ptr,
    lens_ptr,
    scheduled_bs,
    dump,
    T: tl.constexpr,
    R: tl.constexpr,
    W: tl.constexpr,
    E: tl.constexpr,
    PAGES: tl.constexpr,
    NCOL: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_W: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """`_ring_block_kernel` for request ``b`` with its anchor ``a`` and block positions
    ``pos`` at hand (`k31_tail.draft` stages them in the same launch)."""
    s = tl.load(row_slots_ptr + b).to(tl.int64)
    pad = (s < 0) | (b >= scheduled_bs)
    sc = tl.maximum(s, 0)
    t = tl.arange(0, BLOCK_T)
    tm = t < T

    # ring_window_avail. The torch chain clears the block rows' tags first;
    # here the loads and the clear below are unordered, and that is the same
    # because no counted key shares a ring slot with a clear: the keys
    # [a + 2 - W, a] and the block rows [a + 1, a + T] are W + T - 1 <= R
    # positions (checked by the caller), and a request clears only its own
    # slot. Loads past the anchor (a < W - 2) may meet a clear; `rp <= a`
    # drops them. A pad or slotless row reads slot 0; its avail is not used.
    lo = tl.maximum(a + 2 - W, 0)
    j = tl.arange(0, BLOCK_W)
    jm = j < W - 1
    rp = lo + j
    have = tl.load(tag_ptr + sc * R + _floor_mod(rp, R), mask=jm, other=0)
    missing = jm & (have.to(tl.int64) != rp) & (rp <= a)
    avail = tl.maximum(tl.max(tl.where(missing, rp, -1), axis=0) + 1, lo)

    # ring_block_slots, then the block rows' tags cleared
    slot = tl.where(pad, -1, s * R + _floor_mod(pos, R))
    tl.store(slots_ptr + b * T + t, slot, mask=tm)
    clear = tl.full([BLOCK_T], -1, tl.int32)
    tl.store(tag_ptr + tl.where(slot >= 0, slot, dump), clear, mask=tm)

    # fill_ring_rows
    # shortcut: a hole inside the anchor's own page is still read (a page table
    # cannot drop part of a page); no normal path leaves one, and verify is
    # lossless, so it can only cost acceptance. Upgrade to a per-row key floor
    # if a path that punches such holes appears.
    first = tl.maximum(pos - W + 1, 0)
    base = tl.where(avail > first, _floor_div(avail + E - 1, E), _floor_div(first, E))
    base = tl.minimum(base, _floor_div(pos, E))
    c = tl.arange(0, BLOCK_C)
    table = sc * PAGES + _floor_mod(base[:, None] + c[None, :], PAGES)
    table = tl.where(pad, 0, table)
    rows = b * T + t
    tl.store(
        tables_ptr + rows[:, None] * NCOL + c[None, :],
        table.to(tl.int32),
        mask=tm[:, None] & (c[None, :] < NCOL),
    )
    tl.store(
        lens_ptr + rows, tl.where(pad, 1, pos - base * E + 1).to(tl.int32), mask=tm
    )


def ring_block_launch(
    block_rows: int,
    tags: torch.Tensor,  # [state slots, R] int32, the head of tag_store
    tag_store: torch.Tensor,  # tags' flat storage, one dump element past them
    window: int,
    page_tokens: int,
    row_tables: torch.Tensor,  # [>= bs * T, NCOL] int32 out
    row_lens: torch.Tensor,  # [>= bs * T] int32 out
) -> dict:
    """`ring_block_meta`'s launch constants for one read over one ring,
    decided once where the read first meets the ring: the ring's size against
    the window and the page, the tag store's layout and the read's own
    buffers, all fixed for the deployment."""
    R = tags.shape[1]
    if R < window + block_rows - 1 or R % page_tokens:
        raise ValueError(
            f"ring of {R} tokens under window {window}, {block_rows} block rows "
            f"and pages of {page_tokens}"
        )
    if (
        tags.data_ptr() != tag_store.data_ptr()
        or not tags.is_contiguous()
        or tag_store.numel() <= tags.numel()
    ):
        raise ValueError("tags must be the contiguous head of tag_store, dump after")
    if not (row_tables.is_contiguous() and row_lens.is_contiguous()):
        raise ValueError("row_tables and row_lens must be contiguous")
    ncol = row_tables.shape[1]
    return {
        "T": block_rows,
        "R": R,
        "W": window,
        "E": page_tokens,
        "PAGES": R // page_tokens,
        "NCOL": ncol,
        "BLOCK_T": triton.next_power_of_2(block_rows),
        "BLOCK_W": triton.next_power_of_2(max(window - 1, 1)),
        "BLOCK_C": triton.next_power_of_2(ncol),
    }


def ring_block_meta(
    row_slots: torch.Tensor,  # [bs] int32, -1 for none
    anchors: torch.Tensor,  # [bs] int64
    block_positions: torch.Tensor,  # [bs, T]
    slots: torch.Tensor,  # [bs, T] int64 out
    scheduled_bs: int,
    tag_store: torch.Tensor,
    row_tables: torch.Tensor,
    row_lens: torch.Tensor,
    launch: dict,  # `ring_block_launch`'s, for this ring and these buffers
) -> None:
    """The block pass's ring metadata in one launch: the block rows' ring
    slots (-1 for pad and slotless rows) and their tags cleared, then each
    block row's page table into the ring and its key count.

    Row ``(b, i)`` at ``P`` reads its window ``(P - W, P]`` from the page
    holding its first key; the read's window mask trims that page's head.
    When the ring misses a key of the window (a context position up to the
    anchor whose tag is not that position), the span starts past the last
    missing key, rounded up to a page, so a key the ring does not hold is
    never inside it, except in the row's own page, which a row always keeps.
    Rows at or past ``scheduled_bs``, or without a slot, read ring page 0 with
    one key.
    """
    bs, T = block_positions.shape
    # The kernel indexes without bounds checks, where the torch chain raised.
    if (
        T != launch["T"]
        or row_slots.shape != (bs,)
        or anchors.shape != (bs,)
        or slots.shape != (bs, T)
        or row_tables.shape[0] < bs * T
        or row_lens.shape[0] < bs * T
    ):
        raise ValueError(
            f"ring block of {bs} x {T} ({launch['T']} rows launched): row_slots "
            f"{tuple(row_slots.shape)}, anchors {tuple(anchors.shape)}, slots "
            f"{tuple(slots.shape)}, row_tables {tuple(row_tables.shape)}, "
            f"row_lens {tuple(row_lens.shape)}"
        )
    for name, x in (
        ("row_slots", row_slots),
        ("anchors", anchors),
        ("block_positions", block_positions),
        ("slots", slots),
    ):
        if not x.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
    if bs == 0:
        return
    _ring_block_kernel[(bs,)](
        row_slots,
        anchors,
        block_positions,
        slots,
        tag_store,
        row_tables,
        row_lens,
        scheduled_bs,
        tag_store.shape[0] - 1,
        **launch,
    )


@triton.jit(do_not_specialize=["n", "dump"])
def _ring_tag_write_kernel(tag_ptr, slots_ptr, pos_ptr, n, dump, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    s = tl.load(slots_ptr + i, mask=m, other=-1)
    p = tl.load(pos_ptr + i, mask=m, other=0)
    tl.store(tag_ptr + tl.where(s >= 0, s, dump), p.to(tl.int32), mask=m)


def write_ring_tags(
    tag_store: torch.Tensor, slots: torch.Tensor, positions: torch.Tensor
) -> None:
    """`tag_store.index_copy_(0, where(slots >= 0, slots, dump),
    positions.to(int32))` in one launch."""
    n = slots.shape[0]
    if positions.shape != (n,):
        raise ValueError(
            f"slots {tuple(slots.shape)} / positions {tuple(positions.shape)}"
        )
    if n:
        # One block size, so a new prefill length never compiles mid-serve.
        _ring_tag_write_kernel[(-(-n // 1024),)](
            tag_store,
            slots.contiguous(),
            positions.contiguous(),
            n,
            tag_store.shape[0] - 1,
            BLOCK=1024,
        )


@triton.jit
def _saturate(x, fmax):
    # torch.clamp's: a NaN passes through. In fp32, exact both ways for a
    # bf16 / fp16 x and a representable fmax.
    x = x.to(tl.float32)
    return tl.where(x < -fmax, -fmax, tl.where(x > fmax, fmax, x))


@triton.jit(do_not_specialize=["rows_k", "rows_v", "ck", "cv", "sk", "sv"])
def _saturate_kv_kernel(
    k_ptr,
    v_ptr,
    ko_ptr,
    vo_ptr,
    rows_k,
    rows_v,
    ck,
    cv,
    sk,
    sv,
    fmax,
    BLOCK: tl.constexpr,
):
    r = tl.program_id(0)
    c = tl.arange(0, BLOCK)
    mk = c < tl.where(r < rows_k, ck, 0)
    k = tl.load(k_ptr + r * sk + c, mask=mk)
    tl.store(
        ko_ptr + r * ck + c, _saturate(k, fmax).to(ko_ptr.dtype.element_ty), mask=mk
    )
    mv = c < tl.where(r < rows_v, cv, 0)
    v = tl.load(v_ptr + r * sv + c, mask=mv)
    tl.store(
        vo_ptr + r * cv + c, _saturate(v, fmax).to(vo_ptr.dtype.element_ty), mask=mv
    )


def _rows(x: torch.Tensor) -> torch.Tensor:
    """``x`` as ``[rows, last dim]`` without a copy."""
    x2 = x.view(-1, x.shape[-1])
    if x2.stride(-1) != 1:
        raise ValueError(f"saturate_kv needs a unit last stride, got {x.stride()}")
    return x2


def saturate_kv_block(width: int) -> int:
    """`saturate_kv`'s block for K / V rows up to ``width`` wide: decided once,
    where the layer is built."""
    return triton.next_power_of_2(width)


def saturate_kv(
    k: torch.Tensor, v: torch.Tensor, fmax: float, block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``k.clamp(-fmax, fmax), v.clamp(-fmax, fmax)`` in one launch, into new
    contiguous tensors of their shapes. Both must view as rows of unit stride
    (a split of the qkv projection does), at most ``block``
    (`saturate_kv_block`) wide."""
    k2, v2 = _rows(k), _rows(v)
    if max(k2.shape[1], v2.shape[1]) > block:
        raise ValueError(f"K / V rows of {k2.shape[1]} / {v2.shape[1]} past {block}")
    ko = torch.empty(k.shape, dtype=k.dtype, device=k.device)
    vo = torch.empty(v.shape, dtype=v.dtype, device=v.device)
    rows = max(k2.shape[0], v2.shape[0])
    if rows:
        _saturate_kv_kernel[(rows,)](
            k2,
            v2,
            ko,
            vo,
            k2.shape[0],
            v2.shape[0],
            k2.shape[1],
            v2.shape[1],
            k2.stride(0),
            v2.stride(0),
            float(fmax),
            BLOCK=block,
        )
    return ko, vo
