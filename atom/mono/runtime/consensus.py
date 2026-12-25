# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Decisions every TP rank must take alike.

A mono kernel waits in-kernel on every peer rank, so a rank that turned mono off
alone -- or failed to build what the others launch -- leaves the others spinning
on the GPU for ever. Each such decision is a local verdict agreed on over the TP
group's CPU group before anything collective (peer handshake, launch) follows.
"""

from collections.abc import Callable
from typing import TypeVar

from atom.distributed.group_agreement import group_agree

T = TypeVar("T")


class MonoUnsupported(Exception):
    """The loaded model or runtime configuration is outside what mono serves."""


def bind_agreed(bind: Callable[[], T], group) -> T:
    """Return the local result of bind() when every rank accepts it.

    A refusal on any rank raises MonoUnsupported on all ranks before
    the next collective.
    """
    try:
        result = bind()
    except MonoUnsupported:
        group_agree(False, group)
        raise
    except Exception as error:
        group_agree(False, group)
        # Peers see only `another TP rank refused mono`, a MonoUnsupported that
        # LazyRunner catches and falls back on. A rank that failed for some
        # other reason -- an OOM dequantizing latent-MoE weights, say -- has to
        # refuse the same way, or it alone propagates an exception nobody
        # catches and dies while every peer keeps serving. The original is
        # chained, and its type and message are in the refusal text.
        raise MonoUnsupported(f"{type(error).__name__}: {error}") from error
    if not group_agree(True, group):
        raise MonoUnsupported("another TP rank refused mono")
    return result


def tp_uniform_local_validation(
    error: Exception | None,
    *,
    group,
    world_size: int,
    context: str,
) -> None:
    """``bind_agreed``'s verbose form: every rank's refusal reason gathered, so
    the raised message names which rank refused and why. ``error`` is this
    rank's local verdict (None when it passed). Every rank must call it at the
    same point; ``group`` is a CPU (gloo) process group."""

    local = None if error is None else f"{type(error).__name__}: {error}"
    if world_size == 1:
        reports = [local]
    else:
        import torch.distributed as dist

        reports = [None] * world_size
        dist.all_gather_object(reports, local, group=group)
    failed = [
        (rank, report) for rank, report in enumerate(reports) if report is not None
    ]
    if failed:
        detail = "; ".join(f"rank {rank}: {report}" for rank, report in failed)
        raise MonoUnsupported(f"{context}: {detail}")
