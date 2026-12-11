# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The cco communicators MegaMoE operators allocate on, and their teardown.

Shared by the gfx1250 MegaMoE (``mori_v2_prepare_finalize``) and the two-node
MegaMoE (``megamoe_internode_experts``). Each sizes a communicator from its
operator's ``required_vmm_bytes`` before building on it, registers the function
that closes its operators, and ``close_mega_operators`` runs those before the
communicators ATOM created go.
"""

import contextlib
import logging
from collections.abc import Callable
from typing import Any

import torch.distributed as dist

logger = logging.getLogger("atom")

# The one VMM granule a DevComm's resource window takes.
CCO_DEVCOMM_BYTES = 2 << 20

# The communicators ATOM created for MegaMoE itself (see mega_communicator);
# close_mega_operators() destroys them.
_OWN_COMMUNICATORS: list = []
# The all2all manager's communicator, once a MegaMoE has borrowed it. It is sized
# for that MegaMoE alone, and the manager destroys it.
_BORROWED_COMMUNICATOR: Any = None
# Each module's close of the operators it built, in registration order.
_CLOSERS: list[Callable[[], None]] = []


def _broadcast_from_ep_group(value: Any, src: int) -> Any:
    from aiter.dist.parallel_state import get_ep_group

    objs = [value]
    dist.broadcast_object_list(objs, src=src, group=get_ep_group().cpu_group)
    return objs[0]


def _init_cco_comm(
    ep_size: int,
    ep_rank: int,
    ep_src_global_rank: int,
    per_rank_vmm: int,
) -> Any:
    """Collective: create a cco Communicator over the EP group, at the size its
    one caller asked for. Never shared with another caller: each module
    already dedups equal MegaMoEs, and two different ones would overrun a
    communicator sized for either.

    The mori cco unique-id is generated on the EP leader and broadcast over the
    EP gloo cpu_group (mirrors mori.shmem.shmem_torch_process_group_init but for
    the cco fabric). All EP ranks must call this together.
    """
    from mori.cco import Communicator

    uid = Communicator.get_unique_id() if ep_rank == 0 else None
    uid = _broadcast_from_ep_group(uid, src=ep_src_global_rank)
    comm = Communicator.init(ep_size, ep_rank, uid, per_rank_vmm=per_rank_vmm)
    comm.barrier()
    logger.info(
        "[MEGA-CCO] cco Communicator ready: ep_rank=%d ep_size=%d "
        "per_rank_vmm=%.2fGiB",
        ep_rank,
        ep_size,
        per_rank_vmm / (1 << 30),
    )
    return comm


def mega_communicator(
    all2all_manager: Any,
    *,
    ep_size: int,
    ep_rank: int,
    ep_src_global_rank: int,
    per_rank_vmm: int,
) -> Any:
    """The cco communicator a MegaMoE allocates on.

    The EP group's MoriV2All2AllManager owns one: it is created once, at the
    capacity asked for, and destroyed with the process groups -- after
    close_mega_operators(). It cannot grow, so it serves the first MegaMoE
    only; a second, differently shaped one gets a communicator of its own.
    """
    global _BORROWED_COMMUNICATOR
    if _BORROWED_COMMUNICATOR is None:
        _BORROWED_COMMUNICATOR = all2all_manager.get_or_create_cco_communicator(
            per_rank_vmm
        )
        return _BORROWED_COMMUNICATOR
    logger.warning(
        "[MEGA-CCO] the EP group's cco communicator is sized for the first "
        "MegaMoE; this differently shaped one gets its own"
    )
    comm = _init_cco_comm(ep_size, ep_rank, ep_src_global_rank, per_rank_vmm)
    _OWN_COMMUNICATORS.append(comm)
    return comm


def register_closer(close: Callable[[], None]) -> None:
    """Have close_mega_operators() call ``close``, once."""
    if close not in _CLOSERS:
        _CLOSERS.append(close)


def close_mega_operators() -> None:
    """Close every MegaMoE this process built, newest module first, then
    destroy the communicators ATOM created for them.

    The operators live on cco communicators; the all2all manager destroys its
    own with the process groups, so this has to run first (ModelRunner.exit
    does). Collective, as building them was. Every close is attempted; an error
    is raised once all have run.
    """
    global _BORROWED_COMMUNICATOR
    closers = list(_CLOSERS)
    communicators = list(_OWN_COMMUNICATORS)
    _CLOSERS.clear()
    _OWN_COMMUNICATORS.clear()
    _BORROWED_COMMUNICATOR = None
    # ExitStack runs callbacks last-in first-out, and runs the rest when one
    # raises: the closers, newest first, then the communicators ATOM created.
    with contextlib.ExitStack() as stack:
        for comm in communicators:
            stack.callback(comm.destroy)
        for close in closers:
            stack.callback(close)
