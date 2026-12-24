# SPDX-License-Identifier: Apache-2.0
"""Regression tests for eventless side-stream rejoin safety (M3 & M4)."""

from unittest.mock import MagicMock, patch

import pytest
import torch

from atom.utils import region_graph as rg


def test_drain_skips_unforked_stream_and_joins_forked_stream():
    cur = MagicMock()
    alt = MagicMock()

    rg.reset_unjoined_side_streams()
    # M4: when alt_stream was NOT forked in this forward, drain is a no-op
    rg.drain_unjoined_side_streams(cur)
    cur.wait_stream.assert_not_called()

    # When alt_stream WAS forked via note_unjoined_side_stream, drain joins once and clears
    rg.note_unjoined_side_stream(alt)
    rg.note_unjoined_side_stream(alt)  # deduplicated
    rg.drain_unjoined_side_streams(cur)
    cur.wait_stream.assert_called_once_with(alt)

    # Subsequent forward without fork does not wait again
    cur.reset_mock()
    rg.drain_unjoined_side_streams(cur)
    cur.wait_stream.assert_not_called()


def test_recorder_abort_joins_side_stream_before_capture_end():
    events: list[str] = []

    class FakeGraph:
        def capture_begin(self, **kwargs):
            events.append("capture_begin")

        def capture_end(self):
            events.append("capture_end")

    cur = MagicMock()
    cur.wait_stream.side_effect = lambda s: events.append(f"wait:{s}")

    with (
        patch.object(torch.cuda, "CUDAGraph", FakeGraph),
        patch.object(torch.cuda, "current_stream", return_value=cur),
    ):

        def boom():
            rg.note_unjoined_side_stream("alt")
            raise ValueError("capture failed")

        with pytest.raises(ValueError, match="capture failed"):
            rg._record_segments(boom)

    assert events == ["capture_begin", "wait:alt", "capture_end"]


def test_record_whole_joins_side_stream_before_graph_exit_on_exception():
    events: list[str] = []

    class FakeGraphCtx:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            events.append("graph_enter")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append("graph_exit")
            return False

    cur = MagicMock()
    cur.wait_stream.side_effect = lambda s: events.append(f"wait:{s}")

    with (
        patch.object(torch.cuda, "CUDAGraph", MagicMock),
        patch.object(torch.cuda, "graph", FakeGraphCtx),
        patch.object(torch.cuda, "current_stream", return_value=cur),
    ):

        def boom():
            rg.note_unjoined_side_stream("alt_whole")
            raise RuntimeError("whole capture failed")

        with pytest.raises(RuntimeError, match="whole capture failed"):
            rg._record_whole(boom)

    assert events == ["graph_enter", "wait:alt_whole", "graph_exit"]
