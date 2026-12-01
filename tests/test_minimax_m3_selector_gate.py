# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""MiniMax-M3 index top-k: which selector (aiter's or the fused Triton one) a
row is dispatched to -- plain Python, so it runs in the CPU lane against the
aiter/triton stand-ins (tests/test_minimax_m3_index_topk.py needs triton)."""

import pytest
from aiter_stub import atom_without_aiter


@pytest.fixture(scope="module")
def m():
    """`atom.model_ops.minimax_m3.index_topk`; on a host without a usable AITER
    (the CPU job) against its stand-ins, kept for the module's tests."""
    with atom_without_aiter() as load:
        yield load("atom.model_ops.minimax_m3.index_topk")


class TestSelectorDispatch:
    """`_aiter_selector_wins`: which selector a row width is cheaper on.

    The thresholds are a fit to measured device time (the table beside them, gfx950);
    what is asserted is only that it is applied as stated -- monotone in width,
    stricter when the call also emits.
    """

    @staticmethod
    def _gfx950_wins(m, width, emit, decode_max_q=0):
        return m._aiter_selector_wins(
            width,
            emit,
            arch="gfx950",
            selector_rows=1,
            compute_units=256,
            decode_max_q=decode_max_q,
        )

    def test_narrow_rows_stay_on_triton(self, m):
        # Prefill (decode_max_q == 0): below the gates (512 pure / 768 emit) the
        # call stays on the Triton selector.
        for width in (1, 64, m._AITER_MIN_PREFILL_WIDTH - 1):
            assert not self._gfx950_wins(m, width, emit=False)
        for width in (1, 64, m._AITER_MIN_PREFILL_WIDTH_WITH_EMIT - 1):
            assert not self._gfx950_wins(m, width, emit=True)

    def test_emission_raises_the_bar(self, m):
        # A prefill width at/above the pure gate but below the emit gate: aiter
        # without emission, Triton with it.
        assert m._AITER_MIN_PREFILL_WIDTH < m._AITER_MIN_PREFILL_WIDTH_WITH_EMIT
        between = m._AITER_MIN_PREFILL_WIDTH
        assert self._gfx950_wins(m, between, emit=False)
        assert not self._gfx950_wins(m, between, emit=True)

    def test_wide_rows_take_aiter(self, m):
        for width in (m._AITER_MIN_PREFILL_WIDTH_WITH_EMIT, 8192):
            assert self._gfx950_wins(m, width, emit=False)
            assert self._gfx950_wins(m, width, emit=True)

    def test_decode_keeps_the_wider_gate(self, m):
        # Decode (decode_max_q > 0) keeps the wider _AITER_MIN_WIDTH /
        # _AITER_MIN_WIDTH_WITH_EMIT gate, so a width in the prefill band stays on
        # Triton for decode.
        assert not self._gfx950_wins(
            m, m._AITER_MIN_PREFILL_WIDTH, emit=False, decode_max_q=4
        )
        assert not self._gfx950_wins(
            m, m._AITER_MIN_PREFILL_WIDTH_WITH_EMIT, emit=True, decode_max_q=4
        )
        assert self._gfx950_wins(m, m._AITER_MIN_WIDTH, emit=False, decode_max_q=4)
        assert not self._gfx950_wins(m, m._AITER_MIN_WIDTH, emit=True, decode_max_q=4)
        assert self._gfx950_wins(
            m, m._AITER_MIN_WIDTH_WITH_EMIT, emit=True, decode_max_q=4
        )

    def test_prefill_gate_is_gfx950_only(self, m):
        # The prefill gates (512/768) are measured on gfx950; a non-gfx950,
        # non-gfx1250 arch keeps the wider decode gate for prefill, so a width in
        # the prefill band stays on Triton there.
        for emit in (False, True):
            assert not m._aiter_selector_wins(
                m._AITER_MIN_PREFILL_WIDTH_WITH_EMIT,
                emit,
                arch="gfx942",
                selector_rows=1,
                compute_units=256,
                decode_max_q=0,
            )
        # It still crosses at gfx942's (wider) decode gate.
        assert m._aiter_selector_wins(
            m._AITER_MIN_WIDTH,
            False,
            arch="gfx942",
            selector_rows=1,
            compute_units=256,
            decode_max_q=0,
        )

    @pytest.mark.parametrize(
        "width,selector_rows,want",
        [
            (511, 65536, False),
            (512, 8191, False),
            (512, 8192, True),
            (1895, 4104, True),
        ],
    )
    def test_gfx1250_uses_work_per_cu(self, m, width, selector_rows, want):
        assert (
            m._aiter_selector_wins(
                width,
                emit=True,
                arch="gfx1250",
                selector_rows=selector_rows,
                compute_units=256,
            )
            == want
        )

    @pytest.mark.parametrize(
        "width,emit,want",
        [
            (1023, False, False),
            (1024, False, True),
            (2047, True, False),
            (2048, True, True),
        ],
    )
    def test_gfx1250_decode_uses_width_only_gate(self, m, width, emit, want):
        assert (
            m._aiter_selector_wins(
                width,
                emit=emit,
                arch="gfx1250",
                selector_rows=65536,
                compute_units=256,
                decode_max_q=4,
            )
            is want
        )
