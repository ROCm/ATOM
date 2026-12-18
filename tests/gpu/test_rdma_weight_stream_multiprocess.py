# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2024-2026 ATOM Project Contributors

"""The RDMA weight stream between real processes over RCCL, in a group built
by ``stateless_init_torch_distributed_process_group``: one GPU for the sender
and one for each receiver. The harness and the same streams over gloo are
`rdma_weight_stream_multiprocess_harness` / `test_rdma_weight_stream_multiprocess`.
"""

import pytest
import torch
from rdma_weight_stream_multiprocess_harness import (
    CLEAN,
    SENDER_DIES,
    expected,
    streams,
)

# One GPU for the sender, one for a receiver.
pytestmark = pytest.mark.multi_gpu(2)


def test_a_stream_lands_over_rccl():
    world_size = min(3, torch.cuda.device_count())
    reports = streams(world_size, "nccl", scenarios=(CLEAN,))[CLEAN[0]]

    assert reports[0][0] == "sent", reports
    for rank in range(1, world_size):
        assert reports[rank] == ("written", expected()), reports


def test_a_sender_that_dies_mid_stream_fails_it_on_every_receiver_over_rccl():
    """RCCL does not raise when the sender is gone: each receiver sat in the
    next header's broadcast until the group's timeout, when the NCCL watchdog
    ended the process -- in ATOM the runner, and with it the engine. Each now
    fails the stream, and is still there to say so."""
    world_size = min(3, torch.cuda.device_count())
    reports = streams(world_size, "nccl", (SENDER_DIES,), timeout_s=15)
    reports = reports[SENDER_DIES[0]]

    assert reports[0][0] == "died", reports
    for rank in range(1, world_size):
        state, detail = reports[rank]
        assert state == "raised" and "RDMAStreamOutOfStep" in detail, reports
