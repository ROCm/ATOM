# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The "node_swap" placement policy: experts trade slots with experts of the
same node, for MoE layers that run an `ExpertLaunch` over one node or several.

Every rank joins such a launch, and it ends with the busiest one. A rank's work
is its tile groups: an expert with n rows reads its weights ceil(n / tile_rows)
times. The policy lowers the busiest rank's expected groups. It learns from the
rows each slot took, which the launches count, decode included.

Experts stay on their node because the launch sums a row's experts node by node
and rounds each sum: a swap inside a node changes no bit of the output, and no
weight leaves the node.

A rebalance is a chain of small steps, each behind a forward, and behind the
same one on every rank (`EPLBManager` counts the forwards with real tokens):

- the counters and the placement the launches read are copied to the host,
  read two forwards later, when nothing has to wait for them, and gathered;
- each rank plans its share of the layers, one a forward, and the swaps are
  gathered: a layer is planned once, so no two ranks can differ in it;
- the layers move, the largest gain first, one a forward: weights and tables
  on the forwards' stream, so what was launched before reads the old ones.

Rows counted while layers move are dropped, and the next window opens behind
the last move. No placement changes the routes, and a layer moves only for a
gain: under one load the moves end after a few plans, and only another load
starts them again. A plan is made for the rows a forward had on average."""

from __future__ import annotations

import functools
import logging
import math
import time
import zlib
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch

from atom.distributed.group_agreement import group_max_each
from atom.model_ops.eplb_policy import EXPERT_LAUNCHES, PlacementPolicy

logger = logging.getLogger("atom")

# Swaps a layer a rebalance, and those one rank takes part in: the slots of its
# buffer for arriving experts.
MAX_SWAPS = 12
MAX_ARRIVALS = 4
# Tile groups the busiest rank must save by one swap, and by a layer's together.
MIN_SWAP_GAIN = 0.05
MIN_LAYER_GAIN = 0.5
# Tile groups by which a rank behind the busiest one still counts as busy: the
# ranks' groups scatter from launch to launch by more than that.
BUSY_MARGIN = 0.9
# The full decode steps whose rows a window must hold to be planned on.
MIN_FULL_STEPS = 16
# The part of a full step a plan is made for at least, however few rows were
# counted: one for fewer is no better for them, and falls short once more come.
MIN_PLANNED_STEP = 0.75
# How long the ranks may wait for each other in a gather or an exchange while
# they serve. All of them come to it behind the same forward, whose own gather
# they have passed: only a stall takes longer, and it holds every request.
MAX_WAIT = timedelta(minutes=2)


@functools.cache
def _group_table(tile_rows: int, max_rows: int) -> np.ndarray:
    """E[ceil(X / tile_rows)] for X ~ Poisson(m) at m = 0, 1/16, .. max_rows: the
    integral of its slope, the sum of P(X = k * tile_rows) over k >= 0."""
    m = np.arange(1, 16 * max_rows + 1) / 16
    most = max_rows + 12 * math.isqrt(max_rows) + tile_rows
    x = np.arange(tile_rows, most + 1, tile_rows)
    log_factorial = np.array([math.lgamma(v + 1) for v in x])
    log_pmf = np.outer(np.log(m), x) - m[:, None] - log_factorial
    slope = np.concatenate(([1.0], np.exp(-m) + np.exp(log_pmf).sum(axis=1)))
    return np.concatenate(([0.0], np.cumsum(slope[1:] + slope[:-1]) / 32))


def expected_groups(rows: np.ndarray, tile_rows: int, max_rows: int) -> np.ndarray:
    """The tile groups each expert starts in a launch, on average, from its mean
    ``rows`` in one (at most ``max_rows``, the launch's own): Poisson rows."""
    table = _group_table(tile_rows, max_rows)
    return np.interp(16 * rows, np.arange(len(table)), table)


def _busiest(load: np.ndarray) -> float:
    """What a launch waits for: a smooth maximum of the ranks' mean groups. The
    plain one does not see a rank close behind the busiest, whose launches are
    the slowest nearly as often."""
    top = load.max()
    return float(top + BUSY_MARGIN * np.log(np.exp((load - top) / BUSY_MARGIN).sum()))


def plan_layer(
    groups: np.ndarray, owner: np.ndarray, *, num_ranks: int, node_ranks: int
) -> tuple[list[tuple[int, int]], float]:
    """One layer's swaps, pairs of experts in the order they are made, and the
    groups they save on the busiest rank; none under `MIN_LAYER_GAIN`.

    ``groups``: an expert's mean tile groups a launch, ``owner``: its rank, each
    [experts]. A round takes the busiest rank of every node and makes the best
    swap with another rank of that node. A swap counts only by the groups it
    moves, and is best where the two ranks end level: for each expert of the
    busy rank the two experts of the other rank nearest to that are tried."""
    owner = np.array(owner, dtype=np.int64)
    experts, per_rank = np.arange(len(owner)), len(owner) // num_ranks
    load = np.bincount(owner, weights=groups, minlength=num_ranks)
    swaps_of_rank = np.zeros(num_ranks, dtype=np.int64)
    # A rank's sort keys end before the next rank's begin.
    span = 4.0 * groups.max() + load.max() + 1.0
    first = now = _busiest(load)
    swaps: list[tuple[int, int]] = []
    while len(swaps) < MAX_SWAPS:
        # Rank by rank, each from its lightest expert to its heaviest.
        order = np.lexsort((experts, groups, owner))
        key = groups[order] + owner[order] * span
        top = load.max()
        term = np.exp((load - top) / BUSY_MARGIN)
        best, pair = np.inf, None
        for node in range(0, num_ranks, node_ranks):
            ranks = np.arange(node, node + node_ranks)
            busy = node + int(load[ranks].argmax())
            others = ranks[(ranks != busy) & (swaps_of_rank[ranks] < MAX_ARRIVALS)]
            if swaps_of_rank[busy] >= MAX_ARRIVALS or not len(others):
                continue
            mine = order[busy * per_rank : (busy + 1) * per_rank]
            level = groups[mine][:, None] - (load[busy] - load[others]) / 2
            at = np.searchsorted(key, level + others * span)
            for near in (at - 1, at):
                near = np.clip(
                    near, others * per_rank, others * per_rank + per_rank - 1
                )
                moved = groups[mine][:, None] - groups[order[near]]
                total = term.sum() - term[busy] - term[others]
                total = total + np.exp((load[busy] - top - moved) / BUSY_MARGIN)
                total = total + np.exp((load[others] - top + moved) / BUSY_MARGIN)
                i = int(total.argmin())
                if total.flat[i] < best:
                    best = float(total.flat[i])
                    pair = int(mine[i // len(others)]), int(order[near.flat[i]])
        ahead = float(top + BUSY_MARGIN * math.log(best)) if pair else math.inf
        if now - ahead <= MIN_SWAP_GAIN:
            break
        a, b = pair
        load[owner[a]] += groups[b] - groups[a]
        load[owner[b]] += groups[a] - groups[b]
        swaps_of_rank[[owner[a], owner[b]]] += 1
        owner[a], owner[b] = owner[b], owner[a]
        swaps.append(pair)
        now = ahead
    if first - now < MIN_LAYER_GAIN:
        return [], 0.0
    return swaps, first - now


class _HostCopy:
    """The values of a device tensor behind the work queued so far, on their
    way to the host: whoever asks for them later waits only for that work."""

    def __init__(self, tensor: torch.Tensor):
        # Pinned, as `non_blocking` makes a host copy of a device tensor.
        self._values = tensor.to("cpu", non_blocking=True, copy=True)
        self._written = torch.cuda.Event() if tensor.is_cuda else None
        if self._written is not None:
            self._written.record()

    def numpy(self) -> np.ndarray:
        if self._written is not None:
            self._written.synchronize()
        return self._values.numpy()


def _mark(tensor: torch.Tensor) -> Any:
    """The point behind the work queued so far on ``tensor``'s device."""
    if not tensor.is_cuda:
        return time.perf_counter()
    mark = torch.cuda.Event(enable_timing=True)
    mark.record()
    return mark


def _ms_between(first: Any, last: Any) -> float:
    if isinstance(first, float):
        return 1000 * (last - first)
    last.synchronize()
    return first.elapsed_time(last)


class NodeSwapPolicy(PlacementPolicy):
    """`placement_policy: "node_swap"`: no redundant experts, dp_size ==
    ep_size, every placed layer with an `ExpertLaunch` of its own. The first
    look at the load comes `rebalance_interval` // 4 forwards behind the first
    real one, each other `rebalance_interval` forwards behind the end of the
    one before; a look without a gain moves nothing, and the policy goes on. It
    reads no other key of the EPLB config."""

    places_all_layers = True
    gated = False
    launch_counts = True
    buffer_slots = MAX_ARRIVALS

    def __init__(self) -> None:
        self._launch = None
        self._cpu_group = None
        # `slot_rows` where the window began. The counters run for good, a
        # captured graph adds to them: only differences are read, so int32
        # may wrap.
        self._window_start: _HostCopy | None = None
        # The manager's real forward it began behind; 0: its arm point.
        self._window_forward = 0
        # The group's rows of every expert ([layers, experts] int64), halved at
        # each plan before a window joins.
        self._load: np.ndarray | None = None

    def check_deployment(
        self, *, num_logical: int, num_physical: int, ep_size: int, dp_size: int
    ) -> None:
        if num_physical != num_logical or dp_size != ep_size:
            raise RuntimeError(
                "EPLB placement_policy 'node_swap' needs one slot an expert and "
                f"DP attention over the EP group; got {num_logical} experts in "
                f"{num_physical} slots, dp_size={dp_size}, ep_size={ep_size}"
            )

    def start(self, monitor: Any, live: Any) -> None:
        if self.slot_rows is None:
            self.slot_rows = torch.zeros(
                (live.num_layers, live.num_local_physical_experts),
                dtype=torch.int32,
                device=live.physical_to_logical_map.device,
            )
        self._load = np.zeros((live.num_layers, live.num_logical_experts), np.int64)
        self._window_start, self._window_forward = _HostCopy(self.slot_rows), 0
        monitor.set_recording(False)  # nor do routes ATOM's own path places

    def connect(self, manager: Any, placement: Any, ep_ranks: list[int]) -> Any:
        """Refuse what the policy cannot place, on every rank alike, and make
        the group of this rank's node, whose ranks alone trade experts.

        The vote comes first: the ranks are apart by what their weight loads
        differ, and the EP group's gloo group waits hours for them where it
        spans nodes (ATOM_MULTINODE_PG_TIMEOUT_S). The first exchange of a
        device group does not: it takes the communicator's id from the TCP
        store, whose client gives up after 5 minutes."""
        from aiter.dist.parallel_state import get_ep_group

        ep_size, rank = placement.meta.ep_size, placement.meta.ep_rank
        layers = placement.layers.values()
        self._cpu_group = get_ep_group().cpu_group
        launches = {EXPERT_LAUNCHES.get(layer) for layer in layers}
        launch = launches.pop() if len(launches) == 1 else None
        why = None
        if launch is None:
            why = "the MoE layers do not all run one kind of ExpertLaunch"
        elif any(layer.num_fused_shared_experts for layer in layers):
            why = "a shared expert is routed among the experts"
        elif launch.node_ranks < 2 or ep_size % launch.node_ranks:
            why = f"{ep_size} EP ranks do not make nodes of {launch.node_ranks}"
        # One rank's refusal is every rank's: the others would wait for it.
        # What each reads from its own command line has to agree too.
        said = (manager.rebalance_interval, manager.max_rebalances)
        said += (manager.decode_arm_tokens, manager.decode_arm_forwards)
        said += (launch.tile_rows, launch.max_rows, launch.node_ranks) if launch else ()
        said += (0,) * (7 - len(said))
        most = group_max_each(
            (why is not None, *said, *(-v for v in said)), self._cpu_group
        )
        if most[0]:
            why = why or "another rank refuses"
        elif any(high != -low for high, low in zip(most[1:8], most[8:])):
            why = f"the ranks' settings differ; this one has {said}"
        if why is not None:
            raise RuntimeError(f"EPLB placement_policy 'node_swap': {why}")
        self._launch = launch
        _group_table(launch.tile_rows, launch.max_rows * ep_size)
        group = None
        # `new_group` wants every rank to make every group, in one order.
        for first in range(0, ep_size, launch.node_ranks):
            node = ep_ranks[first : first + launch.node_ranks]
            made = torch.distributed.new_group(ranks=node, timeout=MAX_WAIT)
            if first <= rank < first + launch.node_ranks:
                group, mine = made, node
        device = placement.meta.physical_to_logical_map.device
        self._meet_node(group, mine, ep_ranks[rank], device)
        return group

    @staticmethod
    def _meet_node(group: Any, node: list[int], rank: int, device: Any) -> None:
        """A few bytes to and from every other rank of the ``node`` (global
        ranks). RCCL connects two ranks at their first exchange and takes
        memory for it: here the KV cache is not sized yet, and nobody waits."""
        dist = torch.distributed
        # The first exchange of a group has to be one of all its ranks.
        dist.barrier(group=group)
        others = [r for r in node if r != rank]
        mine = torch.full((64,), rank % 251, dtype=torch.uint8, device=device)
        theirs = torch.empty((len(others), 64), dtype=torch.uint8, device=device)
        ops = [dist.P2POp(dist.isend, mine, r, group) for r in others]
        ops += [dist.P2POp(dist.irecv, row, r, group) for row, r in zip(theirs, others)]
        for work in dist.batch_isend_irecv(ops):
            work.wait()
        if theirs[:, 0].tolist() != [r % 251 for r in others]:
            raise RuntimeError(
                f"EPLB placement_policy 'node_swap': rank {rank} heard "
                f"{theirs[:, 0].tolist()} from ranks {others}"
            )

    def plan(self, monitor: Any, ctx: Any) -> None:
        raise NotImplementedError("node_swap plans inside `rebalance`")

    def rebalance(self, manager: Any, placement: Any):
        live, launch = placement.meta, self._launch
        rank, num_ranks = live.ep_rank, live.ep_size
        layer_ids = sorted(placement.layers)
        top_k = int(placement.layers[layer_ids[0]].top_k)
        full_step = launch.max_rows * num_ranks  # rows

        counted, behind = _HostCopy(self.slot_rows), manager._real_forwards
        # The launches read the first table, every move starts from the second.
        slots = _HostCopy(live.logical_to_physical_map.view(live.num_layers, -1))
        experts = _HostCopy(live.physical_to_logical_map)
        yield
        yield
        slot_of_expert, expert_of_slot = slots.numpy(), experts.numpy()
        window = self._gather_window(counted, slot_of_expert, expert_of_slot, num_ranks)
        rows = window[layer_ids].sum(axis=1).min() // top_k
        if rows < MIN_FULL_STEPS * full_step:
            if rank == 0:
                logger.info(
                    "EPLB node_swap: %d rows in the window, %d needed: it goes on",
                    rows,
                    MIN_FULL_STEPS * full_step,
                )
            return
        forwards = behind - max(manager._load_since, self._window_forward)
        step = min(rows / max(1, forwards), full_step)
        step = max(step, MIN_PLANNED_STEP * full_step)
        self._window_start, self._window_forward = counted, behind
        self._load //= 2
        self._load += window

        # Per layer: the groups its swaps save and those of its busiest rank
        # over the mean, in 1/1000, then the swaps, experts counted from 1.
        plans = torch.zeros((live.num_layers, 2 + 2 * MAX_SWAPS), dtype=torch.int64)
        owner = slot_of_expert // live.num_local_physical_experts
        for turn in range(0, len(layer_ids), num_ranks):
            yield
            for layer_id in layer_ids[turn : turn + num_ranks][rank : rank + 1]:
                load = self._load[layer_id]
                mean_rows = load * (step * top_k / max(1, load.sum()))
                groups = expected_groups(mean_rows, launch.tile_rows, full_step)
                swaps, saved = plan_layer(
                    groups,
                    owner[layer_id],
                    num_ranks=num_ranks,
                    node_ranks=launch.node_ranks,
                )
                of_rank = np.bincount(owner[layer_id], weights=groups)
                over = of_rank.max() - of_rank.mean()
                line = [round(1000 * saved), round(1000 * over)]
                line += [expert + 1 for pair in swaps for expert in pair]
                plans[layer_id, : len(line)] = torch.tensor(line)
        yield
        plans = self._reduce(plans, torch.distributed.ReduceOp.SUM)

        moving = [i for i in layer_ids if plans[i, 0] > 0]
        moving.sort(key=lambda i: (-plans[i, 0], i))
        if rank == 0:
            logger.info(
                "EPLB node_swap: %d rows counted in %d forwards, planned for %.0f a "
                "rank; the busiest rank starts %.1f tile groups over the mean (mean "
                "of %d layers); %d layers move by %d swaps, which save %.1f groups "
                "in all: %s",
                rows,
                forwards,
                step / num_ranks,
                plans[layer_ids, 1].mean() / 1000,
                len(layer_ids),
                len(moving),
                np.count_nonzero(plans[:, 2::2]),
                plans[:, 0].sum() / 1000,
                " ".join(map(str, moving)),
            )
        if not moving:
            return
        placement.rebalance_count += 1
        after = expert_of_slot.copy()
        for layer_id in moving:
            slot_of = slot_of_expert[layer_id]
            pairs = plans[layer_id, 2:].reshape(-1, 2) - 1
            for pair in pairs[pairs[:, 0] >= 0]:
                slot_of[pair] = slot_of[pair[::-1]]
            after[layer_id, slot_of] = np.arange(len(slot_of))
        old, new = (
            SimpleNamespace(physical_to_logical_map=torch.from_numpy(placed))
            for placed in (expert_of_slot, after)
        )
        marks = []
        for layer_id in moving:
            yield
            first = _mark(self.slot_rows)
            manager._move([layer_id], old, new, placement=placement)
            marks.append((first, _mark(self.slot_rows)))
        self._window_start = _HostCopy(self.slot_rows)
        self._window_forward = manager._real_forwards
        yield
        yield
        took = [_ms_between(*of_layer) for of_layer in marks]
        # a server's default type is its model's, BF16, which numpy does not know
        took = torch.tensor(took, dtype=torch.float32)
        took = self._reduce(took, torch.distributed.ReduceOp.MAX)
        if rank == 0:
            logger.info(
                "EPLB node_swap: %d layers moved, one behind a forward: %.1f ms on "
                "the slowest rank in all, %.2f ms at most (layer %d)",
                len(moving),
                took.sum(),
                took.max(),
                moving[int(took.argmax())],
            )

    def _reduce(self, values: torch.Tensor, op: Any) -> np.ndarray:
        """``values`` reduced over the ranks, on the host."""
        torch.distributed.all_reduce(
            values, op=op, group=self._cpu_group, async_op=True
        ).wait(MAX_WAIT)
        return values.numpy()

    def _gather_window(
        self,
        counted: _HostCopy,
        slot_of_expert: np.ndarray,
        expert_of_slot: np.ndarray,
        num_ranks: int,
    ) -> np.ndarray:
        """The rows every expert took since the window began, over all ranks:
        [layers, experts] int64. Raises on every rank if the slots the launches
        send their rows to are not those of one placement, the same on all."""
        taken = counted.numpy() - self._window_start.numpy()
        placed = zlib.crc32(slot_of_expert.tobytes()) & 0x7FFFFFFF
        slot_of_expert = slot_of_expert.astype(np.int64)
        inverse = np.argsort(slot_of_expert, axis=1)
        in_order = np.take_along_axis(slot_of_expert, inverse, axis=1)
        torn = (inverse != expert_of_slot).any()
        torn |= (in_order != np.arange(in_order.shape[1])).any()
        mine = torch.from_numpy(np.append(taken, np.int32([placed, torn])))
        everyone = [torch.empty_like(mine) for _ in range(num_ranks)]
        torch.distributed.all_gather(
            everyone, mine, group=self._cpu_group, async_op=True
        ).wait(MAX_WAIT)
        gathered = torch.stack(everyone).numpy()
        if gathered[:, -1].any():
            raise RuntimeError(
                "EPLB node_swap: the slots an expert launch reads are not the live "
                f"placement's on EP ranks {np.flatnonzero(gathered[:, -1]).tolist()}"
            )
        if (gathered[:, -2] != placed).any():
            raise RuntimeError(
                "EPLB node_swap: the ranks hold different expert placements "
                f"(checksums {gathered[:, -2].tolist()})"
            )
        by_slot = np.concatenate(
            gathered[:, :-2].reshape(num_ranks, *taken.shape), axis=1
        )
        return np.take_along_axis(by_slot, slot_of_expert, axis=1).astype(np.int64)
