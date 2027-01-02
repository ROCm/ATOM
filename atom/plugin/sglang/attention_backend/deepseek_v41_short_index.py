# SPDX-License-Identifier: MIT
"""Emit all visible compressed indices for short DeepSeek V4.1 prefills."""

import torch
import triton
import triton.language as tl


@triton.jit
def _visible_indices(
    visible,
    selected,
    candidates,
    topk: tl.constexpr,
    block_size: tl.constexpr,
    num_blocks: tl.constexpr,
    tile: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * tile + tl.arange(0, tile)
    length = tl.load(visible + row)
    tl.store(selected + row * topk + col, tl.where(col < length, col, -1), col < topk)
    if num_blocks:
        tl.store(
            candidates + row * num_blocks + col,
            tl.where(col < tl.cdiv(length, block_size), col, -1),
            col < num_blocks,
        )


class ShortPrefillIndexer:
    def __init__(self, max_end):
        self.max_end = max_end

    def run(self, indexer, hidden, qr, qr_scale, cache, step, rope):
        spec = indexer.spec
        if (
            self.max_end > spec.ratio * indexer.topk
            or torch.cuda.is_current_stream_capturing()
        ):
            return False

        # The FP8 paged scorer emits ascending IDs and pads with -1. A
        # candidate list spans the same KV owner and can hold the entire top-k.
        visible = step.visible[spec.ratio].view(-1)
        selected = visible.new_empty((visible.numel(), indexer.topk), dtype=torch.int32)
        nblocks = indexer.topk_blocks if spec.produces_candidates else 0
        blocks = selected.new_empty((visible.numel(), nblocks)) if nblocks else None
        tile = 256
        grid = (visible.numel(), triton.cdiv(max(indexer.topk, nblocks), tile))
        _visible_indices[grid](
            visible,
            selected,
            blocks if nblocks else selected,
            indexer.topk,
            indexer.block_size,
            nblocks,
            tile,
        )
        indexer._publish(selected, blocks, step)
        return True


def bind_short_prefill_indexer(step, geometry):
    if geometry.index_fp4 or not geometry.index_topk or not step.requests:
        return
    max_end = max(span.end for span in step.requests)
    if max_end > geometry.index_topk * max(geometry.layer_ratios, default=0):
        return

    indexer = ShortPrefillIndexer(max_end)
    if step.indexer is None:
        step.indexer = indexer
    if step.decoder is not None and step.decoder.tail.indexer is None:
        step.decoder.tail.indexer = indexer
