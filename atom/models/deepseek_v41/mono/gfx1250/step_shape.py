# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The decode step shapes the single launch's fixed tables hold: asked by the decode round before the layout
(``round.SingleStepRound``) and by the step's own check on the laid-out step (``StepInputs.precheck``).
"""

import numpy as np

from atom.models.deepseek_v41.mono.gfx1250.config import MAX_REQUESTS, ROWS_PER_REQ
from atom.models.deepseek_v41.mono.gfx1250.tables import BCOLS, ILW


def step_shape_refusal(batch, block_size: int, spans=None) -> str | None:
    """Why the launch cannot take this decode step's shape, or None: its request count, a top-k request, or a
    sequence past the index bound ``ILW`` or the block table's ``BCOLS`` columns. TP-uniform.

    ``spans``: the laid-out step's requests. None before the layout, where the batch bounds them: a span ends at
    most ``ROWS_PER_REQ`` rows (the verify rows) past the sequence's token count, and the device advance only
    moves it lower."""
    requests = batch.total_seqs_num
    if not 1 <= requests <= MAX_REQUESTS:
        return f"request count {requests} (1 to {MAX_REQUESTS})"
    if (np.asarray(batch.top_ks[:requests]) > 0).any():
        return "top_k"
    if spans is None:
        end = int(np.max(batch.context_lens[:requests])) + ROWS_PER_REQ
    else:
        end = max(span.end for span in spans)
    if end > ILW:
        return f"index bound {end} > {ILW}"
    if -(-end // block_size) > BCOLS:
        return f"block table {requests} x {-(-end // block_size)}"
    return None
