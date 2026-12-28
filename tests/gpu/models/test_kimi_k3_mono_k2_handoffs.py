# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""K2's hand-off regions against the runner's indexer offset: the runner
imports Triton, which needs a GPU driver. The hand-offs themselves are
tests/compile_only/models/test_kimi_k3_mono_k2_handoffs.py."""

from atom.models.kimi_k3.mono import runner
from atom.models.kimi_k3.mono.config import MAX_ROWS
from atom.models.kimi_k3.mono.kernels import layer as k2


def test_the_indexer_starts_past_the_k2_regions():
    for s in range(1, MAX_ROWS + 1):
        assert {"rlogp", "lsq"} <= set(k2.peer_layout(s))
        assert not {"rlog", "rpart", "lmsq"} & set(k2.peer_layout(s))
        assert not {"rpart", "lmsq"} & set(k2.scratch_layout(k2.K2Build(s, 2)))

    off = runner.ix_peer_offset(MAX_ROWS)
    assert off >= max(k2.peer_bytes(s) for s in range(1, MAX_ROWS + 1))
