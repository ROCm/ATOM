# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Issuing a segmented copy plan on the GPU: the descriptor kernel moves the
bytes the plan's cuts describe, forwards and backwards (a restore). The
plan's cuts themselves are tested without a GPU in
``tests/test_paged_state_copy_planner.py``.
"""

import numpy as np
import pytest
import torch

from atom.model_ops.attentions.pool_layout.paged_state_copy import (
    DescriptorStaging,
    launch_copy_descriptor,
    plan_segmented_copy,
)


def test_descriptor_kernel_round_trips_random_bytes_with_partial_tail():
    device = torch.device("cuda")
    original = torch.randint(0, 256, (13_117,), dtype=torch.uint8, device=device)
    image = torch.full((14_000,), 0xA5, dtype=torch.uint8, device=device)
    restored = torch.zeros_like(original)

    units = [4096, 4096, image.numel() - 8192]
    unit_bases = np.array(
        [image.data_ptr(), image.data_ptr() + 4096, image.data_ptr() + 8192],
        dtype=np.int64,
    )
    plan = plan_segmented_copy([original.numel()], units, original.numel())

    for slot_ptr, forward in (
        (original.data_ptr(), True),
        (restored.data_ptr(), False),
    ):
        descriptor = np.empty((plan.num_spans, 3), dtype=np.int64)
        plan.write_descriptor(
            descriptor,
            np.array([[slot_ptr]], dtype=np.int64),
            unit_bases[None],
            forward=forward,
        )
        launch_copy_descriptor(torch.from_numpy(descriptor).to(device), plan)

    torch.cuda.synchronize()
    assert torch.equal(restored, original)
    # Bytes beyond total_bytes in the final unit are never touched.
    assert torch.all(image[original.numel() :] == 0xA5)


def test_several_copies_ride_in_one_descriptor():
    """Production batches every op of a step into a single launch."""
    device = torch.device("cuda")
    sources = [
        torch.randint(0, 256, (5_000,), dtype=torch.uint8, device=device)
        for _ in range(3)
    ]
    images = [torch.zeros(6_000, dtype=torch.uint8, device=device) for _ in range(3)]
    plan = plan_segmented_copy([5_000], [2_048, 2_048, 1_904], 5_000)

    descriptor = np.empty((3 * plan.num_spans, 3), dtype=np.int64)
    for i, (src, image) in enumerate(zip(sources, images, strict=True)):
        plan.write_descriptor(
            descriptor[i * plan.num_spans : (i + 1) * plan.num_spans],
            np.array([[src.data_ptr()]], dtype=np.int64),
            np.array(
                [
                    [
                        image.data_ptr(),
                        image.data_ptr() + 2_048,
                        image.data_ptr() + 4_096,
                    ]
                ],
                dtype=np.int64,
            ),
        )
    launch_copy_descriptor(torch.from_numpy(descriptor).to(device), plan)

    torch.cuda.synchronize()
    for src, image in zip(sources, images, strict=True):
        assert torch.equal(image[:5_000], src)


@pytest.mark.parametrize("step_buffers", [1, 2])
def test_steps_staged_behind_a_busy_stream_copy_their_own_bytes(step_buffers):
    """Every step's copy reads its own rows however late the GPU gets to them, and
    with a second buffer the host stages a second step before the GPU is through
    what came before the first."""
    device = torch.device("cuda")
    sources = [
        torch.randint(0, 256, (5_000,), dtype=torch.uint8, device=device)
        for _ in range(7)
    ]
    images = [torch.zeros(6_000, dtype=torch.uint8, device=device) for _ in sources]
    plan = plan_segmented_copy([5_000], [2_048, 2_048, 1_904], 5_000)
    staging = DescriptorStaging(plan.num_spans, device, step_buffers=step_buffers)
    staging.reserve((0,))
    work = torch.randn(8_192, 8_192, device=device)

    def keep_busy():
        nonlocal work
        for _ in range(60):
            work = (work @ work).clamp_(-1, 1)

    def copy(src, image):
        rows = staging.rows()
        ahead = not before.query()
        base = image.data_ptr()
        plan.write_descriptor(
            rows[: plan.num_spans],
            np.array([[src.data_ptr()]], dtype=np.int64),
            np.array([[base, base + 2_048, base + 4_096]], dtype=np.int64),
            forward=True,
        )
        launch_copy_descriptor(staging.upload(0, plan.num_spans), plan)
        keep_busy()
        return ahead

    before = torch.cuda.Event()
    before.record()
    for _ in range(2):  # the kernels are built and loaded before any is timed
        copy(sources[0], images[-1])
        torch.cuda.synchronize()
    keep_busy()
    before.record()
    ahead = [copy(*pair) for pair in zip(sources, images, strict=True)]
    torch.cuda.synchronize()
    for src, image in zip(sources, images, strict=True):
        assert torch.equal(image[:5_000], src)
        assert not image[5_000:].any()
    # The first step always finds its buffer free, the second one only if there
    # is another; the step after that waits for the first one's upload.
    assert ahead[:2] == [True, step_buffers == 2] and not any(ahead[2:])
