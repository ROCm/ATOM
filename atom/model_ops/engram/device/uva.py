# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The UVA gather: this rank's hash heads, read from host memory by the device.

The page-locking, and the host gather this path replaces, stay in `..tables`:
that module is what the prefetch runtime imports, and it has to keep importing
on a machine with no Triton.
"""

import torch
import triton
import triton.language as tl

from atom.model_ops.engram.host_memory import shard_device_address

# bytes a shard's weight address is a multiple of (`UvaGather` checks it): the
# most a lane can read of a row at once
SHARD_ALIGN = 16
# `_uva_lookup_kernel` assumes no alignment of a shard's weight address, so its
# row loads are not widened (`engram_snapshot`'s gather assumes `SHARD_ALIGN`)
_LOOKUP_WEIGHT_ALIGN = tl.constexpr(1)
# (token, head) rows a gathering program reads at once, `UvaGather`'s and
# `engram_snapshot`'s
GATHER_ROWS_PER_PROGRAM = 16
# local heads (a power of 2) an `engram_snapshot` gathering program reads
GATHER_HEADS_PER_PROGRAM = 4


@triton.jit
def uva_table(tables, layer, WEIGHT: tl.constexpr, WEIGHT_ALIGN: tl.constexpr):
    """Layer ``layer``'s shard (its row of `UvaGather.rows`), as `uva_rows`
    reads it, its weight address taken as a multiple of ``WEIGHT_ALIGN``
    bytes (1: no alignment assumed; at most `SHARD_ALIGN`)."""
    row = tables + layer * 4
    weight = tl.multiple_of(tl.load(row).to(tl.pointer_type(WEIGHT)), WEIGHT_ALIGN)
    scales = tl.load(row + 1).to(tl.pointer_type(tl.uint8))
    return weight, scales, tl.load(row + 2), tl.load(row + 3)


@triton.jit
def uva_rows(
    table,
    index,
    valid,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    HAS_SCALE: tl.constexpr,
):
    """Table rows ``index`` of a shard (`uva_table`'s) dequantized, [rows,
    DIM] fp32: zeros off ``valid`` and outside the shard."""
    weight, scales, vocab_start, vocab_end = table
    owned = valid & (index >= vocab_start) & (index < vocab_end)
    local = tl.where(owned, index - vocab_start, 0)
    cols = tl.arange(0, DIM)
    values = tl.load(
        weight + local[:, None] * DIM + cols[None, :],
        mask=owned[:, None],
        other=0.0,
    ).to(tl.float32)
    if HAS_SCALE:
        scale = tl.load(
            scales
            + local[:, None] * (DIM // QUANT_BLOCK)
            + (cols // QUANT_BLOCK)[None, :],
            mask=owned[:, None],
            other=0,
        )
        values = values * (scale.to(tl.int32) << 23).to(tl.float32, bitcast=True)
    return values


@triton.jit
def _uva_lookup_kernel(
    tables,
    ids,
    out,
    num_rows,
    ids_stride_l,
    ids_stride_t,
    out_stride_l,
    HEAD_START: tl.constexpr,
    LOCAL_HEADS: tl.constexpr,
    TOTAL_HEADS: tl.constexpr,
    DIM: tl.constexpr,
    QUANT_BLOCK: tl.constexpr,
    BLOCK_R: tl.constexpr,
    HAS_SCALE: tl.constexpr,
    WEIGHT: tl.constexpr,
):
    """Gather this rank's hash heads from host tables over UVA, dequantize, store:
    layer ``program_id(1)``'s table, its ids and its rows' plane.

    ``tables`` is a row of int64s a layer (``UvaGather``): the weight's and the
    scales' addresses in page-locked HOST memory holding only this rank's
    shard, so a row is addressed by `index - vocab_start`, then vocab_start and
    vocab_end. A head this rank does not own writes zeros, which is what makes
    the all-gather that follows a plain concatenation. The ue8m0 scale byte IS
    an fp32 exponent field, so its decode is a shift.

    The grid is persistent and strides over the rows rather than taking one
    program a row: the table dwarfs any TLB, so the win is in reusing warmed
    translations. It holds at most one program a CU, fewer when the caller
    caps it (``UvaGather``'s ``max_programs``); any grid writes every row once.
    """
    layer = tl.program_id(1)
    table = uva_table(tables, layer, WEIGHT, _LOOKUP_WEIGHT_ALIGN)
    ids += layer * ids_stride_l
    out += layer * out_stride_l
    cols = tl.arange(0, DIM)
    for base in tl.range(
        tl.program_id(0) * BLOCK_R, num_rows, tl.num_programs(0) * BLOCK_R
    ):
        rows = base + tl.arange(0, BLOCK_R)
        valid = rows < num_rows
        head = HEAD_START + rows % LOCAL_HEADS
        token = (rows // LOCAL_HEADS).to(tl.int64)
        index = tl.load(
            ids + token * ids_stride_t + head,
            mask=valid & (head < TOTAL_HEADS),
            other=-1,
        ).to(tl.int64)
        values = uva_rows(
            table, index, valid & (head < TOTAL_HEADS), DIM, QUANT_BLOCK, HAS_SCALE
        )
        tl.store(out + rows[:, None] * DIM + cols[None, :], values, mask=valid[:, None])


_TL_DTYPES = {
    torch.float8_e4m3fn: tl.float8e4nv,
    torch.bfloat16: tl.bfloat16,
    torch.float16: tl.float16,
    torch.float32: tl.float32,
}


def uva_grid(num_rows: int, block: int, sms: int, max_programs: int = 0) -> int:
    """The programs a layer of `_uva_lookup_kernel`: one a ``block`` of rows,
    at most one a CU (``sms``), at most ``max_programs`` when it is positive
    (0: no cap)."""
    grid = min(-(-num_rows // block), sms)
    if max_programs > 0:
        grid = min(grid, max_programs)
    return grid


class UvaGather:
    """The UVA gather of a run of layers' host tables (one launch for all of
    them), bound once: ``tables`` maps each layer id to its table, in the
    order the kernel reads them (``layer_ids``), and each table's registered
    shard (``table.enable_uva()``) is a row of the device table the kernel
    reads. The tables share their row width, quantization and weight dtype;
    the shards are held here, so a table closed under a bound gather keeps its
    memory until the gather goes. ``head_start`` / ``local_heads``: this
    rank's heads of the ``total_heads`` a token's ids hold, the ones it reads.
    The same read in `engram_snapshot`'s launch splits them: a program
    ``heads_per_program`` heads of ``tokens_per_program`` tokens
    (`GATHER_ROWS_PER_PROGRAM` rows), ``num_head_programs`` programs a layer.
    """

    def __init__(
        self,
        tables,
        device,
        *,
        head_start: int,
        local_heads: int,
        total_heads: int,
    ) -> None:
        self.layer_ids = tuple(tables)
        self.head_start = head_start
        self.local_heads = local_heads
        self.total_heads = total_heads
        tables = list(tables.values())
        shards = [t.registered_shard() for t in tables]
        first = tables[0]
        if any(
            (t.head_dim, t.quantized, t.block_size, s[0].dtype)
            != (first.head_dim, first.quantized, first.block_size, shards[0][0].dtype)
            for t, s in zip(tables, shards)
        ):
            raise ValueError("engram UVA tables of one gather must share a layout")
        self.layers = len(tables)
        self.head_dim = first.head_dim
        self._shards = shards
        self.quant_block = first.block_size or 1
        self.quantized = first.quantized
        dtype = shards[0][0].dtype
        if dtype not in _TL_DTYPES:
            raise ValueError(
                f"engram UVA gather: table dtype {dtype} is not one of "
                f"{sorted(map(str, _TL_DTYPES))}"
            )
        self.weight_dtype = _TL_DTYPES[dtype]
        # the device's addresses of the page-locked shards, which the kernel
        # dereferences from this table
        rows = [
            [shard_device_address(w), shard_device_address(s), start, end]
            for w, s, start, end in shards
        ]
        if any(weight % SHARD_ALIGN for weight, *_ in rows):
            raise ValueError(
                f"engram UVA shards must start at a multiple of {SHARD_ALIGN} B"
            )
        self.rows = torch.tensor(rows, dtype=torch.int64, device=device)
        self._sms = torch.cuda.get_device_properties(device).multi_processor_count
        # the local heads rounded up to a power of 2, at most a program's
        self.heads_per_program = min(
            1 << (max(local_heads, 1) - 1).bit_length(), GATHER_HEADS_PER_PROGRAM
        )
        self.num_head_programs = max(1, -(-local_heads // self.heads_per_program))
        self.tokens_per_program = GATHER_ROWS_PER_PROGRAM // self.heads_per_program

    def check_out(self, out: torch.Tensor, num_tokens: int) -> None:
        """``out`` must be [layers, num_tokens, local_heads, head_dim] with a
        layer's rows contiguous, row ``token * local_heads + head`` at
        ``row * head_dim``: where the gathers write them (this one's and
        `engram_snapshot`'s)."""
        want = (self.layers, num_tokens, self.local_heads, self.head_dim)
        if out.shape != want or not out[0].is_contiguous():
            raise ValueError(
                f"engram UVA output is {tuple(out.shape)} of strides "
                f"{out.stride()}, expected {want} with a layer's rows contiguous"
            )

    def __call__(
        self,
        ids: torch.Tensor,
        out: torch.Tensor,
        *,
        max_programs: int = 0,
    ) -> None:
        """Fill `out` ([layers, tokens, local_heads, head_dim], device) from
        `ids` ([layers, tokens, total_heads]), a layer's from its table.

        `ids` holds the FULL index matrix of each layer -- every rank sees every
        index and skips the ones outside its shard, so no index exchange is
        needed. Heads this rank does not own are left as zeros for the
        caller's all-gather.

        `max_programs` caps the programs a layer (the grid's first axis);
        0 keeps the default, one a CU. The kernel strides over the
        rows, so the cap changes how many CUs the gather holds, not its result.
        """
        num_tokens = ids.shape[1]
        num_rows = num_tokens * self.local_heads
        if num_rows == 0:
            return
        if ids.shape[0] != self.layers:
            raise ValueError(
                f"engram UVA ids {tuple(ids.shape)} are not of {self.layers} layers"
            )
        self.check_out(out, num_tokens)
        block = GATHER_ROWS_PER_PROGRAM
        grid = uva_grid(num_rows, block, self._sms, max_programs)
        _uva_lookup_kernel[(grid, self.layers)](
            self.rows,
            ids,
            out,
            num_rows,
            ids.stride(0),
            ids.stride(1),
            out.stride(0),
            HEAD_START=self.head_start,
            LOCAL_HEADS=self.local_heads,
            TOTAL_HEADS=self.total_heads,
            DIM=self.head_dim,
            QUANT_BLOCK=self.quant_block,
            BLOCK_R=block,
            HAS_SCALE=self.quantized,
            WEIGHT=self.weight_dtype,
        )
