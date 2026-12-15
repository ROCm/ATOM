"""FlyDSL PAGE-to-tile expansion for the V4.1 indexer."""

import flydsl.compiler as flyc
import flydsl.expr as fx

_CURRENT_STREAM = fx.Stream(None)


@flyc.kernel
def _expand(
    pages: fx.Tensor,
    batches: fx.Tensor,
    output: fx.Tensor,
    units: fx.Constexpr,
    width: fx.Int32,
):
    token = fx.block_idx.x
    column = fx.block_idx.y * 256 + fx.thread_idx.x
    if column < width:
        batch = batches[token, 0]
        if batch >= 0:
            page = pages[batch, column // units]
            output[token, column] = page * units + column % units
        else:
            output[token, column] = fx.Int32(0)


@flyc.jit
def expand_pages(
    pages: fx.Tensor,
    batches: fx.Tensor,
    output: fx.Tensor,
    units: fx.Constexpr,
    tokens: fx.Int32,
    width: fx.Int32,
    stream: fx.Stream = _CURRENT_STREAM,
):
    """Expand each selected PAGE into consecutive tile IDs on the caller stream."""
    _expand(pages, batches, output, units, width).launch(
        grid=(tokens, (width + 255) // 256, 1),
        block=(256, 1, 1),
        stream=stream,
    )
