# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""_ChunkedSendTiming: parts add up per name, and the log line formats with and
without the dispatcher's stamps."""

import logging

from aiter_stub import stubbed_aiter


def test_parts_and_log(caplog):
    with stubbed_aiter("aiter.ops", "aiter.ops.communication"):
        from atom.kv_transfer.disaggregation.mooncake.mooncake_connector import (
            _ChunkedSendTiming,
        )
    t = _ChunkedSendTiming()
    t.mark()
    t.add("wait_chunk")
    t.add("write")
    t.mark()
    t.add("write")
    t.chunks, t.src_blocks, t.computed_blocks = 2, 10, 3
    assert set(t.parts) == {"wait_chunk", "write"}
    assert all(v >= 0.0 for v in t.parts.values())
    with caplog.at_level(logging.INFO, logger="atom"):
        t.log("r1", 2, {}, 4096)
        t.log(
            "r2",
            0,
            {"_submitted_at": t.t0, "_pending_since": t.t0 - 1.0},
            4096,
            path="direct",
        )
    lines = [r.getMessage() for r in caplog.records if " send: req=" in r.getMessage()]
    assert len(lines) == 2
    assert "req=r1, pp_rank=2, computed_blocks=3, chunks=2, src_blocks=10" in lines[0]
    assert "est_bytes=40960, pending=-1.000, executor=-1.000" in lines[0]
    assert "pending=1.000, executor=0.000" in lines[1]
    assert lines[0].startswith("[PRODUCER] chunked send: ")
    assert lines[1].startswith("[PRODUCER] direct send: ")
