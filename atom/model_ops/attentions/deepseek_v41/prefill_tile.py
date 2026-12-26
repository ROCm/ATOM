# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Query tile of the packed-cache prefill (``BatchStep.query_tile``), chosen
once a step by the DSV4.1 metadata builder."""

from functools import lru_cache

# gfx1250 prefills 384 queries a chunk: fewer gathers and attention launches on
# long prompts. A chunk's scratch is min(query_tile, tokens) * rows_per_query
# gathered rows. Over a forward's own rows rows_per_query is fixed, so the tile
# bounds the scratch whatever the number of requests. The bounded-replay
# decoder's last layer queries one row a request over the index buffer of the
# whole tail: a tile no smaller than the request count gathers all of it, and at
# 384 the int32 element offsets of the gather overflow from 52 requests of
# window rows. Past 16 requests, the most measured with 384, the tile is 32.
_GFX1250_PREFILL_TILE = 384
_GFX1250_MAX_REQUESTS = 16
_DEFAULT_PREFILL_TILE = 32


@lru_cache(maxsize=1)
def _is_gfx1250() -> bool:
    # Imported lazily and cached: no GPU or aiter work at module import.
    from aiter.jit.utils.chip_info import get_gfx_runtime

    return get_gfx_runtime() == "gfx1250"


def _prefill_query_tile(running_bs: int) -> int:
    """Queries per `packed_prefill` chunk for a step laid out for
    ``running_bs`` requests."""
    if _is_gfx1250() and running_bs <= _GFX1250_MAX_REQUESTS:
        return _GFX1250_PREFILL_TILE
    return _DEFAULT_PREFILL_TILE
