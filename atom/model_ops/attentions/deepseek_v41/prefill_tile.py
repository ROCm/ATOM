# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Query tile of the packed-cache prefill, chosen per call by its DSV4.1 callers."""

from functools import lru_cache

# gfx1250 prefill runs 384-query chunks while at most this many prompts prefill
# together. A bigger chunk amortizes the per-chunk gather/launch cost on long
# prompts. Above the limit the upstream 32 stays: the per-call scratch is
# query_tile * rows_per_query gathered rows, so it must stay small when many
# prompts are in flight.
_LOW_CONC_PREFILL_TILE = 384
_LOW_CONC_MAX_SEQS = 16
_DEFAULT_PREFILL_TILE = 32


@lru_cache(maxsize=1)
def _is_gfx1250() -> bool:
    # Imported lazily and cached: no GPU or aiter work at module import.
    from aiter.jit.utils.chip_info import get_gfx

    return get_gfx() == "gfx1250"


def _prefill_query_tile(num_prefill_seqs: int) -> int:
    """Queries per `packed_prefill` chunk for a call that prefills
    `num_prefill_seqs` sequences."""
    if _is_gfx1250() and num_prefill_seqs <= _LOW_CONC_MAX_SEQS:
        return _LOW_CONC_PREFILL_TILE
    return _DEFAULT_PREFILL_TILE
