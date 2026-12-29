# SPDX-License-Identifier: MIT
"""DP ranks as threads of one process: an all-gather through a barrier, the
stand-in for a DP group's ``all_gather`` in single-process tests.

On a GPU every thread launches on the same stream, so a rank's copy is
ordered before any peer's read of it.
"""

import threading

import torch


class ThreadAllGather:
    """``world`` ranks' all-gather; ``rank(i)`` is rank ``i``'s group view
    (``world_size``, ``rank_in_group``, ``all_gather``). A failing rank calls
    ``abort()`` so its peers leave the barrier instead of hanging."""

    def __init__(self, world: int):
        self.world = world
        self.slots = [None] * world
        self.barrier = threading.Barrier(world)

    def abort(self):
        self.barrier.abort()

    def rank(self, rank: int):
        shared = self

        class Group:
            world_size = shared.world
            rank_in_group = rank

            def all_gather(self, t, dim=0, use_custom=True):
                shared.barrier.wait()
                shared.slots[rank] = t.clone()
                shared.barrier.wait()
                out = torch.cat(shared.slots, dim)
                shared.barrier.wait()
                return out

        return Group()


def run_ranks(world: int, rank_main):
    """Run ``rank_main(rank, group)`` on ``world`` threads sharing one
    ``ThreadAllGather``; their results, in rank order. The first error a rank
    raises is re-raised here."""
    exchange = ThreadAllGather(world)
    results, errors = [None] * world, []

    def run(rank):
        try:
            results[rank] = rank_main(rank, exchange.rank(rank))
        except BaseException as e:  # noqa: BLE001 -- re-raised below
            errors.append(e)
            exchange.abort()

    threads = [threading.Thread(target=run, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        # A peer's BrokenBarrierError only follows the real failure.
        errors.sort(key=lambda e: isinstance(e, threading.BrokenBarrierError))
        raise errors[0]
    return results
