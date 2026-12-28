# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""D2H reuse through a real asynchronous copy on the GPU: one copy a send and no
allocation once the slots are warm. tests/test_output_transfer.py checks the
queues' reuse, FIFO lifetime and owned outputs on the CPU with a fake stream."""

import pytest
import torch
from test_output_transfer import assert_owned_output

from atom.model_engine.output_transfer import D2HQueue
from atom.spec_decode.status import SpecStatusQueue


@pytest.mark.parametrize("status", [False, True])
def test_gpu_async_copy_count_and_reuse(status):
    stream, producer = torch.cuda.Stream(), torch.cuda.Stream()
    queue = SpecStatusQueue(128, stream) if status else D2HQueue(640, stream)
    with torch.cuda.stream(producer):
        zeros = torch.zeros(256, dtype=torch.int32, device="cuda")
        sources = []
        for i, bs in enumerate((64, 63, 64, 1, 128)):
            if status:
                source = (
                    zeros[: 2 * bs].view(2, bs)
                    if i % 2
                    else torch.arange(3 * bs, dtype=torch.int32, device="cuda").view(
                        3, bs
                    )[:2]
                )
            else:
                source = torch.arange(bs * 5, dtype=torch.int32, device="cuda").view(
                    bs, 5
                )
            sources.append(source)
        ready = torch.cuda.Event()
        ready.record(producer)
    # Warm the peak outstanding slots, then change every slot's active shape.
    for source in sources:
        queue.send(source, ready=ready)
    for _ in sources:
        queue.receive()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU]
    ) as profile:
        for source in sources:
            queue.send(source, ready=ready)
        outputs = [queue.receive() for _ in sources]
    op_counts = {event.key: event.count for event in profile.key_averages()}
    assert op_counts.get("aten::copy_", 0) == len(sources)
    assert op_counts.get("aten::empty", 0) == op_counts.get("aten::empty_like", 0) == 0
    for output, source in zip(outputs, sources, strict=True):
        assert_owned_output(output, source.cpu().numpy(), status=status)
