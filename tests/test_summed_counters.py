# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.metrics.summed_counters.SummedCounters`: when the sums are written."""

from unittest import mock

from atom.metrics.summed_counters import SummedCounters


def test_sums_are_written_once_a_second_or_when_forced():
    counter, other, sums = mock.Mock(), mock.Mock(), SummedCounters()
    sums.add(counter)
    sums.write_due(10.0)
    counter.inc.assert_called_once_with(1)

    sums.add(counter, 0.25)
    sums.add(counter, 0.5)
    sums.add(other, 2)
    assert sums.unwritten and not sums.due(10.9)
    sums.write_due(10.9)
    assert counter.inc.call_count == 1

    sums.write_due(10.9, force=True)
    assert counter.inc.call_args == mock.call(0.75)
    other.inc.assert_called_once_with(2)
    assert not sums.unwritten

    # The forced write starts the next second.
    sums.add(counter)
    sums.write_due(11.5)
    assert counter.inc.call_count == 2
    sums.write_due(11.9)
    assert counter.inc.call_count == 3


def test_nothing_summed_writes_nothing_and_leaves_the_next_write_due():
    counter, sums = mock.Mock(), SummedCounters()
    sums.write_due(10.0, force=True)
    sums.add(counter)
    sums.write_due(10.1)
    counter.inc.assert_called_once_with(1)
