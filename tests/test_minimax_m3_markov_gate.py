# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The MiniMax-M3.1 DSpark sharded-Markov bs gate (`_markov_atomic_fits`): the
single-launch atomic fold at small M, the two-stage sharded-TP argmax fallback
above it. CI-runnable (no GPU, aiter/triton stubbed), so the dispatch is covered
in the lane where ``test_minimax_m3_markov_atomic.py`` (GPU-gated) is skipped."""

from aiter_stub import atom_without_aiter


def test_markov_bs_gate_atomic_then_fallback():
    with atom_without_aiter() as load:
        dspark = load("atom.models.minimax_m3.dspark")

    assert dspark._MARKOV_ATOMIC_MAX_ROWS == 512
    # atomic fold at and below the gate; sharded-TP fallback above it
    assert dspark._markov_atomic_fits(1)
    assert dspark._markov_atomic_fits(128)
    assert dspark._markov_atomic_fits(512)
    assert not dspark._markov_atomic_fits(513)
    assert not dspark._markov_atomic_fits(2048)
