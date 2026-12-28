# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Structured output on a GPU: the asynchronous snapshot and mask transfers,
and the packed mask applied to device logits. The rest, and the same mask
cases on the CPU: test_structured_output.py."""

from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from structured_output_helpers import (
    ascii_controller,
    batch,
    check_buffer_reuse_growth_and_changing_batches,
    check_packed_mask_preserves_exact_logits_and_unrequested_rows,
)

from atom.structured_output.utils import StructuredOutputMask


@pytest.fixture
def controller(monkeypatch):
    return ascii_controller(monkeypatch)


def test_gpu_snapshot_overlap_reorder_and_replay(controller):
    first = batch(controller)
    p = controller.apply(torch.zeros(1, 1, 128, device="cuda"), first, None)
    controller.commit(torch.tensor([[ord("{")]], device="cuda"), first, p)
    assert not controller.states[11].pending
    second = batch(controller, initial=False)
    md = NS(
        target_logits_indices_np=np.array([0, 1]),
        bonus_logits_indices_np=np.array([2]),
        num_draft_tokens_np=np.array([2]),
        input_ids=torch.tensor([0, ord('"'), ord("x")], device="cuda"),
    )
    controller.prepare(second, md)
    md.input_ids.fill_(ord("!"))
    md.target_logits_indices_np.fill(99)
    logits = torch.zeros(3, 128, device="cuda")
    p = controller.apply(logits.unsqueeze(1), second, md)
    assert torch.isfinite(logits[0, ord('"')]) and torch.isfinite(logits[1, ord("x")])
    controller.commit(
        torch.tensor([[ord('"'), ord("x"), -1]], device="cuda"), second, p
    )
    # Scheduler acknowledges only '{'; replay must roll back the rest.
    replay = batch(controller, [ord("{")], initial=False, prefill=1)
    logits = torch.zeros(1, 128, device="cuda")
    controller.apply(logits.unsqueeze(1), replay, None)
    assert torch.isfinite(logits[0, ord('"')])
    controller.release([11])
    assert not controller.states


def test_cancelled_async_snapshot_does_not_reuse_live_buffer(controller):
    b = batch(controller)
    p = controller.apply(torch.zeros(1, 1, 128, device="cuda"), b, None)
    controller.commit(torch.tensor([[ord("{")]], device="cuda"), b, p)
    controller.release([11])
    b = batch(controller, request_id=12, schema={"const": 3})
    p = controller.apply(torch.zeros(1, 1, 128, device="cuda"), b, None)
    controller.commit(torch.tensor([[ord("3")]], device="cuda"), b, p)
    controller._finish_commit()
    assert set(controller.states) == {12} and not controller.errors


def test_large_row_stride_uses_64_bit_addresses():
    stride = 2**30 + 17
    if torch.cuda.mem_get_info()[0] < 6 * 2**30:
        pytest.skip("requires 6 GiB free GPU memory for a >2**31 element offset")
    logits = torch.empty_strided(
        (3, 33), (stride, 1), device="cuda", dtype=torch.float16
    )
    logits.fill_(7)
    buffer = StructuredOutputMask(33)
    masks = buffer.prepare(2, logits.device)
    masks.fill_(-1)
    masks[0, 1] = 0  # mask row 2, token 32, beyond the signed-int32 offset limit
    masks[1, 0] = 0  # also exercise row zero
    buffer.apply(logits.unsqueeze(1), [2, 0])
    actual = logits.cpu()
    expected = torch.full((3, 33), 7, dtype=torch.float16)
    expected[2, 32] = -float("inf")
    expected[0, :32] = -float("inf")
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("vocab", [1, 31, 32, 33, 127, 129, 131073])
def test_packed_mask_preserves_exact_logits_and_unrequested_rows(device, dtype, vocab):
    check_packed_mask_preserves_exact_logits_and_unrequested_rows(device, dtype, vocab)


@pytest.mark.parametrize("device", ["cuda"])
def test_buffer_reuse_growth_and_changing_batches(device):
    check_buffer_reuse_growth_and_changing_batches(device)


def test_async_reuse_across_streams_keeps_each_batch_mask():
    buffer = StructuredOutputMask(4097)
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    outputs = []
    for i in range(40):
        with torch.cuda.stream(streams[i % 2]):
            logits = torch.ones(8, 4097, device="cuda")
            masks = buffer.prepare(8, logits.device)
            masks.fill_(-1 if i % 2 else 0)
            buffer.apply(logits.unsqueeze(1), list(range(8)))
            outputs.append(logits)
    for stream in streams:
        stream.synchronize()
    for i, logits in enumerate(outputs):
        assert torch.all(logits == (1 if i % 2 else -float("inf")))
