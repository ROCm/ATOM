# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""`atom.metrics.summed_counters.SummedCounters`: when the sums are written."""

from unittest import mock

from atom.metrics.summed_counters import SummedCounters


def test_sums_are_written_once_a_second_or_when_forced():
    counter, sums = mock.Mock(), SummedCounters()
    sums.write_due(10.0, force=True)  # nothing summed: the next write stays due
    sums.add(counter)
    sums.write_due(10.1)
    counter.inc.assert_called_once_with(1)

    sums.add(counter, 0.25)
    sums.add(counter, 0.5)
    sums.write_due(11.0)
    assert counter.inc.call_count == 1 and sums.unwritten
    sums.write_due(11.0, force=True)
    assert counter.inc.call_count == 2 and not sums.unwritten

    # The forced write starts the next second.
    sums.add(counter)
    sums.write_due(11.9)
    assert counter.inc.call_count == 2
    sums.write_due(12.0)
    assert counter.inc.call_args_list == [mock.call(n) for n in (1, 0.75, 1)]
