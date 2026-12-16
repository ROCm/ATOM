# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Whether a deployment takes the shared mono LM head, from what needs no
FlyDSL: ``ATOM_MONO_ENABLE``, the arch, the TP size and the TP group's peer
memory. The runner asks it before it loads the launch (``head``), so a
deployment the head does not serve never imports its kernels;
``head.MonoLmHead.refusal`` adds what the launch's own shapes decide."""

from aiter.jit.utils.chip_info import get_gfx

from atom.config import get_current_atom_config
from atom.mono.runtime.deployment import peer_memory_refusals
from atom.utils import envs

# the architecture and TP sizes the launch is built and measured for
ARCH = "gfx950"
SERVED_TPS = (2, 4, 8)

# The widest verify step (rows) the launch is measured to beat ATOM's picks on,
# by (TP, vocab shard rows, hidden, rows a request) on ARCH; any other shape is
# not capped (``head.bind_verify_head``).
#
# TP4 [50016, 6144], 8 rows a request (MiniMax-M3.1, DSpark k=7, ctx 240K; LM
# head per greedy step, launch vs ATOM's picks): 16 rows 108 vs ~138 us, 32
# rows 118 vs ~147 us, 64 rows 136 vs ~117 us; 40-56 rows not measured.
#
# TP4 [50512, 8192], 8 rows a request (Muse-Spark-Open, DSpark k=7), measured
# on the real weights and TP4 (interleaved event timing, 24 calls a width):
# mono vs the picks' p50 at 8/16/24/32/40/48/56/128 rows is 179/182/188/194/
# 205/203/229/340 us vs 213/220/204/203/203/199/203/210 us -- the crossover is
# 32 rows (4 requests); the launch wins through 32 and loses from 40, widening
# with the batch.
MEASURED_MAX_ROWS = {(4, 50016, 6144, 8): 32, (4, 50512, 8192, 8): 32}


def measured_max_rows(tp: int, vocab: int, hidden: int, rq: int) -> int | None:
    """The widest verify step the launch takes on a TP-``tp`` shard of
    [``vocab``, ``hidden``] with ``rq`` rows a request, None (no cap) where
    no crossover was measured."""
    return MEASURED_MAX_ROWS.get((tp, vocab, hidden, rq))


def deployment_refusal(tp: int) -> str | None:
    """Why this deployment's TP group of ``tp`` does not take the launch,
    None where it does: the same on every rank of the group."""
    if not envs.ATOM_MONO_ENABLE:
        return "ATOM_MONO_ENABLE is off"
    if get_gfx() != ARCH:
        return f"built for {ARCH}"
    if tp not in SERVED_TPS:
        return f"TP {tp}: built for {SERVED_TPS}"
    for holds, why in peer_memory_refusals(get_current_atom_config()):
        if not holds:
            return why
    return None
