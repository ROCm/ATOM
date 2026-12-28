# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The DSpark aux taps against the hi runtime's own layer module, which needs
FlyDSL and AITER (the hi device code re-exports atom.mono.device's
primitives). The keys themselves are pure Python and checked in
tests/test_deepseek_v41_mono_hi_aux_tap_key.py, which holds `_layers`."""

import inspect

from test_deepseek_v41_mono_hi_aux_tap_key import _layers


def test_hi_layer_takes_full_r_a():
    """The hi runtime's ``window_layer_blocks`` takes ``full_r_a`` and
    ``residual_layout`` leaves 1 row replicated under "auto"."""
    from atom.models.deepseek_v41.mono.hi.v41 import layer as L

    assert "full_r_a" in inspect.signature(L.window_layer_blocks).parameters
    # (RESIDUAL "auto", the schedules' default; the same at every served TP size)
    for tp in (2, 4, 8):
        assert L.residual_layout(tp, rows=6) == "sharded"
        assert L.residual_layout(tp, rows=1) == "replicated"
    m = _layers(L)
    assert m._key(37, 6)[-1] == "full_r_a"
    assert m._key(36, 6)[-1] is False and m._key(37, 1)[-1] is False
