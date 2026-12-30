# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A bound on the requests admitted with a KV load from an offload tier to land.

A tier runs a fixed number of loads at once on each worker, its load threads.
A load admitted past them waits in the workers' queue, and its request already
holds the destination blocks: they evict cached prefixes, and the load lands no
sooner. With ATOM_MAX_PARKED_LOADS a request takes one of a bounded number of
lanes when it is admitted with a load and gives it back when the load is done on
every pipeline stage. One that admission comes to and that needs a lane while all
are held is set aside: it keeps its place in `waiting` and holds no KV block and
no seat, and the requests behind it are still admitted. The next lane goes to the
first request set aside, in the order admission takes the queue in. Without a free
seat, or KV blocks for its prompt, admission stops at it first, as ever. A request
that loads a state image alone takes no lane. Only the Mooncake Store's loads are
bounded: the others have not been run with it.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from atom.utils import envs

if TYPE_CHECKING:
    from atom.kv_transfer.disaggregation.base import KVConnectorSchedulerBase
    from atom.model_engine.block_manager import AdmissionProbe, BlockManager
    from atom.model_engine.sequence import Sequence

logger = logging.getLogger("atom")


class LoadLanes:
    """The lanes of one scheduler's tier and the requests set aside for one."""

    # A pass ends once it has set aside this many. Each took a lookup, which some
    # tiers answer on the scheduler thread, and no slot, block or budget would end
    # the pass before the whole queue is asked. The next pass goes on behind them.
    MAX_PER_PASS = 64

    def __init__(self, connector: KVConnectorSchedulerBase, limit: int) -> None:
        self._connector = connector
        self.limit = limit
        # Requests of `waiting` set aside for a lane, by id.
        self._set_aside: set[int] = set()
        # The scheduler's tick of the last one, and how many that pass set aside.
        self._tick = -1
        self._num_this_pass = 0

    def is_full(self, num_spare: int = 0) -> bool:
        return self._connector.num_requests_loading() >= self.limit - num_spare

    def admits_early_load(self) -> bool:
        """Whether a load may start ahead of its request's turn: not on the
        last lane, which is the queue head's, nor past a request set aside."""
        return not self._set_aside and not self.is_full(num_spare=1)

    def has_set_aside(self, seq: Sequence) -> bool:
        """Whether `seq` was set aside, a lane free or not: one lane that frees up
        is for one of them, not for all. The windows of the lookups sent ahead
        (`Scheduler._lookup_window`), of `ShortestFirstAdmission` and of
        `waiting_retention` do not count it."""
        return seq.id in self._set_aside

    def still_waits(self, seq: Sequence) -> bool:
        """Whether `seq` was set aside and every lane is still held."""
        return seq.id in self._set_aside and self.is_full()

    def set_aside(
        self,
        seq: Sequence,
        block_manager: BlockManager,
        probe: AdmissionProbe,
        *,
        tick: int,
    ) -> bool:
        """Whether `seq`, about to be admitted on `probe` with a tier load, has
        to wait for a lane. Its lookup asked for the load before the HBM probe,
        so the tier decides again on the prefix `allocate` would keep: a prefix
        that covers the tier's hit loads nothing and needs no lane."""
        if not self.is_full():
            return False
        num_hbm_tokens, joint = block_manager.preview_allocation(seq, probe)
        if not self._connector.will_load(seq, num_hbm_tokens, joint):
            return False
        self._set_aside.add(seq.id)
        if tick != self._tick:
            self._tick, self._num_this_pass = tick, 0
        self._num_this_pass += 1
        return True

    def ends_pass(self) -> bool:
        """Whether the pass that just set a request aside looks no further."""
        return self._num_this_pass >= self.MAX_PER_PASS

    def forget(self, seq_id: int) -> None:
        """`seq_id` was admitted or left the scheduler."""
        self._set_aside.discard(seq_id)

    def statistics(self) -> dict[str, int]:
        return {
            "load_lanes_held": self._connector.num_requests_loading(),
            "load_lanes_limit": self.limit,
            "requests_waiting_load_lane": len(self._set_aside),
        }


def choose_load_lanes(
    connector: KVConnectorSchedulerBase | None, dp_size: int
) -> LoadLanes | None:
    """The lanes ATOM_MAX_PARKED_LOADS asks for; None when it asks for none, and,
    which is logged, under data parallelism or without a tier it bounds."""
    asked = envs.ATOM_MAX_PARKED_LOADS
    if not asked:
        return None
    if dp_size > 1:
        # A lane that frees up is refilled by a prefill pass, which the DP group
        # releases together: the bound has not been run there.
        logger.warning(
            "ATOM_MAX_PARKED_LOADS=%s does nothing with data parallelism", asked
        )
        return None
    concurrent = 0 if connector is None else connector.num_concurrent_loads()
    if not concurrent:
        logger.warning(
            "ATOM_MAX_PARKED_LOADS=%s does nothing here: it bounds the loads of "
            "mooncake_store alone",
            asked,
        )
        return None
    # Twice what the tier runs at once: a lane is taken a step or more before
    # its load reaches a thread, and the threads must not run dry meanwhile.
    limit = 2 * concurrent if asked == "auto" else int(asked)
    logger.info(
        "parked tier loads bounded at %d (the tier runs %d at once)", limit, concurrent
    )
    return LoadLanes(connector, limit)
