# SPDX-License-Identifier: MIT

"""Temperature-scaled softmax on selected LM head rows."""

import torch
import triton
import triton.language as tl

from atom.model_ops.spec_sampling.softmax_tiles import max_of_tiles, tile_max_sumexp


@triton.jit
def _scaled_tile(logits, rows, temperatures, row, tile, vocab, BLOCK: tl.constexpr):
    source_row = tl.load(rows + row).to(tl.int64)
    temp = tl.load(temperatures + row)
    ids = tile * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(logits + source_row * vocab + ids, ids < vocab, other=-float("inf"))
    return x.to(tl.float32) / temp, ids


@triton.jit(do_not_specialize=["num_tiles"])
def _indexed_softmax_stats(
    logits, rows, temperatures, maxima, sums, vocab, num_tiles, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    x, ids = _scaled_tile(logits, rows, temperatures, row, tile, vocab, BLOCK)
    tile_max, tile_sum = tile_max_sumexp(x, ids < vocab)
    tl.store(maxima + row * num_tiles + tile, tile_max)
    tl.store(sums + row * num_tiles + tile, tile_sum)


@triton.jit(do_not_specialize=["num_tiles"])
def _indexed_softmax_write(
    logits,
    rows,
    temperatures,
    maxima,
    sums,
    probs,
    vocab,
    num_tiles,
    BLOCK: tl.constexpr,
    BLOCK_TILES: tl.constexpr,
):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    tile_ids = tl.arange(0, BLOCK_TILES)
    maxes, row_max = max_of_tiles(maxima, row * num_tiles, 1, num_tiles, BLOCK_TILES)
    tile_sums = tl.load(
        sums + row * num_tiles + tile_ids, tile_ids < num_tiles, other=0
    )
    # All-masked tiles have zero mass. Use their sum as-is to propagate NaNs.
    z = tl.sum(
        tl.where(
            maxes == -float("inf"), tile_sums, tile_sums * tl.exp(maxes - row_max)
        ),
        axis=0,
    )
    x, ids = _scaled_tile(logits, rows, temperatures, row, tile, vocab, BLOCK)
    tl.store(
        probs + row.to(tl.int64) * vocab + ids, tl.exp(x - row_max) / z, ids < vocab
    )


def indexed_temperature_softmax(
    logits: torch.Tensor, rows: torch.Tensor, temperatures: torch.Tensor
) -> torch.Tensor:
    """FP32 probabilities from contiguous logits and one FP32 temperature per row.

    Each pass takes the LM head row and scales it inside the vocab tile. The
    writer combines the tile statistics locally, so it needs no separate
    kernel or buffer for row statistics, gathered logits, or scaled logits.
    """
    assert logits.ndim == 2 and logits.is_contiguous()
    assert rows.ndim == 1 and rows.is_contiguous()
    assert temperatures.shape == rows.shape and temperatures.is_contiguous()
    assert temperatures.dtype == torch.float32
    num_rows, vocab = rows.numel(), logits.shape[1]
    probs = torch.empty((num_rows, vocab), device=logits.device, dtype=torch.float32)
    if not num_rows:
        return probs
    block = 4096
    tiles = triton.cdiv(vocab, block)
    maxima = torch.empty((num_rows, tiles), device=logits.device, dtype=torch.float32)
    sums = torch.empty_like(maxima)
    _indexed_softmax_stats[(num_rows, tiles)](
        logits, rows, temperatures, maxima, sums, vocab, tiles, block, num_warps=8
    )
    _indexed_softmax_write[(num_rows, tiles)](
        logits,
        rows,
        temperatures,
        maxima,
        sums,
        probs,
        vocab,
        tiles,
        block,
        triton.next_power_of_2(tiles),
        num_warps=8,
    )
    return probs
