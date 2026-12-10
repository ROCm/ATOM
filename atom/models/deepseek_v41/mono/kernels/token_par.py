# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Token parallel: a rank's view of an S-row step as its own S / TP tokens
(``atom.mono.plan.shard.own_rows``), the per-token stages running on it
unchanged."""

import flydsl.expr as fx

from atom.models.deepseek_v41.mono.kernels.dims import HC, HIDDEN, Q_RANK
from atom.mono.plan.shard import own_rows

# a token's row in each per-token kernel argument, in bytes
TOKEN_ROW_BYTES = {
    "res_in": HC * HIDDEN * 2,
    "res_out": HC * HIDDEN * 2,
    "pend": HIDDEN * 2,
    "normed": HIDDEN * 2,
    "x": HIDDEN * 2,
    "aux": HIDDEN * 2,
    "out": HIDDEN * 2,
    "pre_in": HC * 4,
    "post_in": HC * 4,
    "comb_in": HC * HC * 4,
    "pre_out": HC * 4,
    "post_out": HC * 4,
    "comb_out": HC * HC * 4,
    "pos": 8,
    "ring_rows": 4,
    "qr_out": Q_RANK,
    "qrs_out": Q_RANK // 32,
}
# layer 0's (``AttnPreBuild.embed_in``): its residual input is the embedding
EMBED_ROW_BYTES = dict(TOKEN_ROW_BYTES, res_in=HIDDEN * 2)


def own_view(c, names, row_bytes=TOKEN_ROW_BYTES):
    """``c`` seen from this rank's tokens: S their count, ``t0`` the first one's
    row of the step, and each per-token argument in ``names`` moved to it (a
    token's row: ``row_bytes``). The move is the view's (``own_lo``,
    ``own_rows``): an argument a stage reads afresh on it
    (``kernargs.stage_args``) is moved alike."""
    t0, n = own_rows(c["S"], c["d"].ranks, c["rank"])
    lo = fx.Int64(t0)
    args = dict(c["args"])
    rows = {name: row_bytes[name] for name in names}
    for name, size in rows.items():
        args[name] = args[name] + lo * size
    return c | {"S": n, "args": args, "t0": t0, "own_lo": lo, "own_rows": rows}
