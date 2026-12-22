# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Host side of ``indexer_cp_deal_flydsl.deal_blocks`` (ATOM_M3_CP_DEAL): the
grids it serves, and the same arithmetic on Python ints.

Requests i of L_i live blocks (T in all) on G = requests x P workgroups: every
chunk is S blocks (a request's last one fewer), a workgroup scores one chunk of
one request, and S is the smallest size >= 1 with sum(ceil(L_i / S)) <= G.

- S is S0 = max(1, ceil(T / G)) or S0 + 1. A size that fits has T <= S G. S0 + 1
  fits: sum(ceil(L_i / (S0 + 1))) <= (T + requests S0) / (S0 + 1)
  <= S0 (G + requests) / (S0 + 1) <= G wherever S0 <= P, and
  S0 <= ceil(local / P) <= P once local <= P^2 (T <= requests x local).
- S <= ceil(max(L_i) / P), the longest share of a grid that gives each request P
  workgroups: that size takes at most P chunks a request. So no batch has a longer
  workgroup than before, and a share still fits the window that P was sized for.
"""

import functools
import logging

logger = logging.getLogger("atom")

MAX_REQUESTS = 32  # a request a lane of a wave32

_declined: set[str] = set()  # the kinds of reason `log_deal` has logged


def refusal(requests: int, programs: int, local: int) -> str | None:
    """Why ``deal_blocks`` does not serve a grid (requests, programs) over at most
    ``local`` blocks a request, None where it does."""
    if requests < 2:
        return "one request: nothing to deal"
    if requests > MAX_REQUESTS:
        return f"{requests} requests, a wave holds {MAX_REQUESTS}"
    if programs * programs < local:
        return f"{local} blocks a request on {programs} workgroups: over P^2"
    if requests * (programs + 2) >= 1 << 16:
        return f"{requests * programs} workgroups: their count overflows 16 bits"
    return None


@functools.cache
def log_deal(refused: str | None) -> None:
    """Say once that a scorer's workgroups are dealt by length, once a kind of reason
    that they are not: the counts in it change with the batch size."""
    if refused is None:
        logger.info("ATOM_M3_CP_DEAL armed: indexer CP scorer dealt by context length")
        return
    kind = "".join(c for c in refused if not c.isdigit())
    if kind not in _declined:
        _declined.add(kind)
        logger.info("ATOM_M3_CP_DEAL declined: %s", refused)


def live_blocks(length: int, rank: int, world: int, local: int, blocks: int) -> int:
    """Blocks rank ``rank`` of ``world`` scores of a request of ``length`` tokens:
    its round-robin share of the request's 128-token blocks, at most ``local`` of
    the launch's ``blocks``."""
    held = min((length + 127) // 128, blocks)
    return min(max(0, (held - rank + world - 1) // world), local)


def chunk_blocks(live, programs: int) -> int:
    """S: the blocks a workgroup scores at most, for the requests' ``live`` blocks."""
    groups = len(live) * programs
    size = max(1, -(-sum(live) // groups))
    fits = sum(-(-n // size) for n in live) <= groups
    return size if fits else size + 1


def deal_blocks(live, programs: int, xcds: int = 1):
    """[(request, start, count)] of the grid's workgroups by linear id
    (program x requests + column); count 0: no share. ``xcds`` > 1: chunk k runs
    on XCD k // ceil(chunks / xcds), where every XCD has that many workgroups."""
    groups, size = len(live) * programs, chunk_blocks(live, programs)
    chunks = [
        (i, start, min(size, n - start))
        for i, n in enumerate(live)
        for start in range(0, n, size)
    ]
    per = -(-len(chunks) // xcds)
    if xcds == 1 or per > groups // xcds:
        place = list(range(groups))
    else:
        place = [
            g % xcds * per + g // xcds if g // xcds < per else len(chunks)
            for g in range(groups)
        ]
    return [chunks[k] if k < len(chunks) else (0, 0, 0) for k in place]
