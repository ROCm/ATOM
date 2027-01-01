# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Rank-local verdicts every rank of a CPU process group takes alike (via its
bound DP CPU sync transport when registered, else Gloo).

Every rank must call these at the same point; ``group`` None is a single rank.
"""

from collections.abc import Sequence

import numpy as np
import torch

from atom.distributed.shm_dp_sync import (
    get_dp_cpu_sync,
    gloo_all_gather_i32,
    gloo_all_reduce_max_i64,
    gloo_all_reduce_sum_i64_inplace,
)


def group_all_gather_i32(values: Sequence[int], group, world_size: int) -> np.ndarray:
    """All-gather int32 ``values`` across ``group`` into shape ``(n, world_size)``."""
    if group is None or world_size <= 1:
        return np.array(values, dtype=np.int32).reshape(len(values), 1)
    if (sync := get_dp_cpu_sync(group)) is not None:
        return sync.all_gather_i32(values)
    return gloo_all_gather_i32(values, group, world_size)


def group_max_each(values: Sequence[int], group) -> tuple[int, ...]:
    """For each position of ``values``, the largest any rank of ``group``
    passed there, in one collective."""
    if group is None:
        return tuple(values)
    if (sync := get_dp_cpu_sync(group)) is not None:
        return sync.all_reduce_max_i64(values)
    return gloo_all_reduce_max_i64(values, group)


def group_sum_i64_inplace(tensor: torch.Tensor, group) -> None:
    """In-place int64 element-wise SUM across ``group`` (no-op if None)."""
    if group is None:
        return
    if (sync := get_dp_cpu_sync(group)) is not None:
        sync.all_reduce_sum_i64_inplace(tensor)
    else:
        gloo_all_reduce_sum_i64_inplace(tensor, group)


def group_min_each(values: Sequence[int], group) -> tuple[int, ...]:
    """For each position of ``values``, the smallest any rank of ``group``
    passed there, in one collective."""
    return tuple(-v for v in group_max_each([-v for v in values], group))


def group_max(value: int, group) -> int:
    """The largest ``value`` any rank of ``group`` passed."""
    return group_max_each((value,), group)[0]


def group_min(value: int, group) -> int:
    """The smallest ``value`` any rank of ``group`` passed."""
    return -group_max(-value, group)


def group_agree(ok: bool, group) -> bool:
    """True when every rank of ``group`` passed ``ok`` true."""
    return not group_max(int(not ok), group)


def world_cpu_group():
    """The CPU group of every rank; None for a single rank."""
    if not (dist.is_initialized() and dist.get_world_size() > 1):
        return None
    from aiter.dist.parallel_state import get_world_group

    return get_world_group().cpu_group


def kv_ready_barrier(group) -> None:
    """Wait until every rank has built its KV cache: this rank's device work,
    then a barrier on ``group``, the world CPU group (`world_cpu_group`).

    Not a device barrier on the default group: where this is that group's only
    device collective (no mixed prefill-decode profile, no PP, TP on one node),
    RCCL would build a whole communicator for it after the KV budget is set.
    Where the default group has other device collectives it builds one anyway,
    so the CPU wait is never worse.
    """
    if group is None:
        return
    torch.cuda.synchronize()
    dist.barrier(group=group)


def agree_kv_budget(
    free: int,
    available_for_kv_budget: int,
    groups,
) -> tuple[int, int]:
    """Minimum free memory and KV budget over each group larger than one rank.

    Returns ``(free, available_for_kv_budget)``, the values every rank of the
    groups takes alike. Callers must do any check that can raise on the
    returned values, not on their own ``free``.
    """
    for group in groups:
        if group.world_size > 1:
            free = group_min(free, group.cpu_group)
            available_for_kv_budget = group_min(
                available_for_kv_budget, group.cpu_group
            )
    return free, available_for_kv_budget
