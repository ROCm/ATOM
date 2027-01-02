# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""How far a pipeline stage launches ahead of its GPU (ATOM_PP_LAUNCH_LEAD)."""

import logging

import torch

from atom.utils import envs

logger = logging.getLogger("atom")


class _BoundedSlotEvent:
    """The event a ``forward_vars`` slot is reused behind, which also waits until the
    GPU has begun the forward `lead` slots before."""

    def __init__(self, done, begun, earlier) -> None:
        self._done, self._begun, self._earlier = done, begun, earlier

    def synchronize(self) -> None:
        self._earlier.synchronize()
        self._done.synchronize()

    def record(self, stream=None) -> None:
        self._done.record(stream)
        self._begun.record(stream)


def bound_launch_lead(slot_events: list) -> list:
    """`slot_events`, one a slot of the ring, which alone lets a stage launch one fewer
    forwards ahead than it has slots. Each holds memory: temporaries that another stream
    still reads are not reused before the GPU is past them."""
    lead = envs.ATOM_PP_LAUNCH_LEAD
    if not 0 < lead < len(slot_events):
        return slot_events
    logger.info("pipeline stage: at most %d forwards launched ahead of the GPU", lead)
    begun = [torch.cuda.Event() for _ in slot_events]
    return [
        _BoundedSlotEvent(done, begun[i], begun[i - lead])
        for i, done in enumerate(slot_events)
    ]
