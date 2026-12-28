# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""CPU storage for testing the production head peer mappings."""

from types import SimpleNamespace

import pytest
import torch

LOCAL_BASE = 11
PEER_BASES = 12


def open_cpu_peers(head_module, head, rank=0, allocations=None):
    """Map local storage at rank with sentinel bases and record allocation sizes."""

    def allocate(owner, nbytes, group, tp_rank, tp_size, device, *, plain_bytes):
        assert owner is head and tp_rank == rank
        if allocations is not None:
            allocations.append((nbytes, plain_bytes))
        return (
            SimpleNamespace(
                bytes=torch.empty(nbytes, dtype=torch.uint8),
                plain=torch.empty(plain_bytes, dtype=torch.uint8),
                kernel_args=lambda: {
                    "sym": LOCAL_BASE,
                    "peers": PEER_BASES,
                    "rank": rank,
                },
            ),
            None,
        )

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(head_module, "owned_peer_buffer", allocate)
        patch.setattr(torch.cuda, "synchronize", lambda _: None)
        patch.setattr(torch.distributed, "barrier", lambda group: None)
        head.open_peers(None, rank)
