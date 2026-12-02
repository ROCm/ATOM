# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""aiter's ``graph_capture`` on a capture stream that lives as long as the process.

aiter's ``graph_capture`` (``aiter.dist.parallel_state``) makes a new
``torch.cuda.Stream()`` for every capture. What aiter caches per stream is keyed by the
stream's handle and is never dropped with the stream: the fused-MoE stage-2 scratch is a
grow-only dict keyed by ``(device, stream, slot)`` (``aiter/fused_moe.py``,
``_STAGE2_SCRATCH``). So every capture after the first, which here means every wake of a
slept engine and every recapture, left a new scratch buffer behind: about 0.25 GiB per
rank and capture on DeepSeek-V4.1, until the GPU ran out.

The capture stream carries nothing between captures, so one stream per device does: the
same caches are found again and nothing is added. The groups are entered in aiter's order
with the one context, as aiter's own ``graph_capture`` does.
"""

from __future__ import annotations

import contextlib

import torch

_streams: dict[int, torch.cuda.Stream] = {}


def capture_stream() -> torch.cuda.Stream:
    """The current device's capture stream, made on first use."""
    device = torch.cuda.current_device()
    if device not in _streams:
        _streams[device] = torch.cuda.Stream()
    return _streams[device]


@contextlib.contextmanager
def graph_capture():
    """``aiter.dist.parallel_state.graph_capture`` with `capture_stream` as its stream."""
    from aiter.dist import parallel_state as ps

    context = ps.GraphCaptureContext(capture_stream())
    with contextlib.ExitStack() as stack:
        stack.enter_context(ps.get_tp_group().graph_capture(context))
        for group in (ps.get_pp_group(), ps.get_dp_group(), ps.get_ep_group()):
            if group is not None and group.device_communicator is not None:
                stack.enter_context(group.graph_capture(context))
            if ps._DCP is not None and ps._DCP.world_size > 1:
                stack.enter_context(ps._DCP.graph_capture(context))
        for group in ps._CUSTOM.values():
            stack.enter_context(group.graph_capture(context))
        yield context
