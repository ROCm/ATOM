"""EPLB module-A runtime helpers (statistics only)."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext
from dataclasses import dataclass
from functools import partial, wraps
from types import SimpleNamespace
from typing import Any

import torch
from aiter.dist.parallel_state import get_tp_group

from atom.config import get_current_atom_config
from atom.model_ops.eplb_comm import (
    AsyncEplbWorker,
    EplbCommunicator,
    PendingLayerCommit,
    create_eplb_communicator,
    create_eplb_groups,
)
from atom.model_ops.eplb_policy import (
    PlacementPlan,
    PlacementPolicy,
    PlanContext,
    physical_load_to_logical_load,
)
from atom.model_ops.eplb_slot_order import SlotOrderPolicy
from atom.model_ops.eplb_swap import SwapPolicy
from atom.model_ops.expert_load_stats import ExpertLoadStats, count_physical_load
from atom.utils import envs

try:
    import triton
    import triton.language as tl

    _EPLB_HAS_TRITON = True
except ImportError:
    _EPLB_HAS_TRITON = False

import logging

logger = logging.getLogger("atom")

BufferCopyPlan = list[tuple[int, int]]


@dataclass(frozen=True)
class _LocalCopyAction:
    src_slot: int
    dst_slot: int


@dataclass(frozen=True)
class _P2PAction:
    logical_expert_id: int
    peer_rank: int
    local_slot: int


def balanced_packing(
    weight: torch.Tensor, num_packs: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack weighted items into equal-size packs with greedy LPT.

    Args:
        weight: [num_layers, num_items], non-negative.
        num_packs: number of packs.

    Returns:
        pack_index: [num_layers, num_items] int32
        rank_in_pack: [num_layers, num_items] int32
    """
    assert weight.dim() == 2, "weight must be rank-2 [num_layers, num_items]"
    assert num_packs > 0, "num_packs must be > 0"
    num_layers, num_items = weight.shape
    assert (
        num_items % num_packs == 0
    ), "num_items must be divisible by num_packs for equal-cardinality packing"
    cap = num_items // num_packs
    # Do all bookkeeping in Python lists (per-element tensor index/.item() carries
    # dispatch overhead even on CPU); materialize tensors once at the end.
    weight_rows = weight.cpu().tolist()
    pack_index_rows: list[list[int]] = []
    rank_in_pack_rows: list[list[int]] = []
    for layer in range(num_layers):
        wl = weight_rows[layer]
        # Descending by weight, tie-break by original index (stable).
        order = sorted(range(num_items), key=lambda i: (-wl[i], i))
        loads = [0.0] * num_packs
        counts = [0] * num_packs
        pi = [0] * num_items
        rip = [0] * num_items
        for item in order:
            # Deterministic tie-break: lower load, then lower count, then lower pack id.
            best = min(
                (p for p in range(num_packs) if counts[p] < cap),
                key=lambda p: (loads[p], counts[p], p),
            )
            pi[item] = best
            rip[item] = counts[best]
            counts[best] += 1
            loads[best] += wl[item]
        pack_index_rows.append(pi)
        rank_in_pack_rows.append(rip)
    pack_index = torch.tensor(pack_index_rows, dtype=torch.int32, device=weight.device)
    rank_in_pack = torch.tensor(
        rank_in_pack_rows, dtype=torch.int32, device=weight.device
    )
    return pack_index, rank_in_pack


def replicate_experts(
    weight: torch.Tensor, num_physical: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Greedy replication by max(weight / replica_count).

    Args:
        weight: [num_layers, num_logical]
        num_physical: total physical experts per layer.

    Returns:
        physical_to_logical: [num_layers, num_physical] int32
        physical_rank: [num_layers, num_physical] int32
        logical_replica_count(logcnt): [num_layers, num_logical] int32
    """
    assert weight.dim() == 2, "weight must be rank-2 [num_layers, num_logical]"
    num_layers, num_logical = weight.shape
    assert num_logical > 0, "num_logical must be > 0"
    assert (
        num_physical >= num_logical
    ), "num_physical must be >= num_logical for replication"
    extra = num_physical - num_logical
    weight_rows = weight.to(torch.float32).cpu().tolist()
    logcnt_rows: list[list[int]] = []
    phy2log_rows: list[list[int]] = []
    phyrank_rows: list[list[int]] = []
    for layer in range(num_layers):
        wl = weight_rows[layer]
        cnt_l = [1] * num_logical
        for _ in range(extra):
            # Greedy: replicate the expert with the highest per-replica load.
            target = max(range(num_logical), key=lambda e: wl[e] / cnt_l[e])
            cnt_l[target] += 1
        logcnt_rows.append(cnt_l)
        p2l = [0] * num_physical
        prank = [0] * num_physical
        k = 0
        for e in range(num_logical):
            for r in range(cnt_l[e]):
                p2l[k] = e
                prank[k] = r
                k += 1
        assert k == num_physical
        phy2log_rows.append(p2l)
        phyrank_rows.append(prank)
    dev = weight.device
    logcnt = torch.tensor(logcnt_rows, dtype=torch.int32, device=dev)
    phy2log = torch.tensor(phy2log_rows, dtype=torch.int32, device=dev)
    phyrank = torch.tensor(phyrank_rows, dtype=torch.int32, device=dev)
    return phy2log, phyrank, logcnt


def _build_logical_to_physical_map(
    physical_to_logical: torch.Tensor,
    physical_rank: torch.Tensor,
    logcnt: torch.Tensor,
    *,
    old_p2l: torch.Tensor | None = None,
    num_gpus: int | None = None,
) -> torch.Tensor:
    """Build the padded logical_to_physical map from p2l + rank + logcnt.

    With `old_p2l`, the placement is first settled in place against it (see
    `_keep_slots_stable`) and l2p is derived from the settled maps, so the two
    cannot drift apart.
    """
    if old_p2l is not None:
        assert num_gpus is not None, "num_gpus is required to keep slots stable"
        settled, settled_rank = _keep_slots_stable(
            physical_to_logical, physical_rank, old_p2l, num_gpus
        )
        physical_to_logical.copy_(settled)
        physical_rank.copy_(settled_rank)
    num_layers, num_physical = physical_to_logical.shape
    assert (
        physical_rank.shape == physical_to_logical.shape
    ), "physical_rank shape must match physical_to_logical"
    _, num_logical = logcnt.shape
    cur = int(logcnt.max().item())
    assert cur > 0, "every logical expert must have at least one replica"

    device = physical_to_logical.device
    p2l = physical_to_logical.to(torch.int64)
    prank = physical_rank.to(torch.int64)
    counts = logcnt.to(torch.int64)

    # An out-of-range rank stays inside the flat buffer -- it just lands in the
    # next logical expert's slots -- so the scatter below cannot catch it.
    assert bool(
        ((p2l >= 0) & (prank >= 0) & (prank < counts.gather(1, p2l.clamp_min(0)))).all()
    ), "physical rank out of logical expert range"

    layer = torch.arange(num_layers, dtype=torch.int64, device=device).unsqueeze(1)
    linear = ((layer * num_logical + p2l) * cur + prank).flatten()
    physical = (
        torch.arange(num_physical, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(num_layers, -1)
        .flatten()
    )
    out = torch.full(
        (num_layers * num_logical * cur,), -1, dtype=torch.int32, device=device
    )
    out.scatter_(0, linear, physical)

    l2p = out.view(num_layers, num_logical, cur)
    # Duplicate (expert, rank) pairs would silently drop a replica in scatter_.
    assert bool(
        ((l2p >= 0).sum(-1) == counts).all()
    ), "logical expert has missing physical ranks"
    return l2p


def _keep_slots_stable(
    p2l: torch.Tensor,
    phyrank: torch.Tensor,
    old_p2l: torch.Tensor | None,
    num_gpus: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Permute each rank's slots so an expert that stays on the rank keeps its
    old slot.

    Slot order within a rank is free -- balancedness is a per-rank aggregate --
    so this only relabels an already-decided placement, turning "moved to another
    slot on the same rank" into "did not move", which the migration planner skips
    instead of copying. Cross-rank moves are untouched.

    Ties break on the lowest index throughout: every rank runs this on its own
    and their migration plans must pair up, so the permutation has to be a
    function of the maps alone.
    """
    if old_p2l is None or old_p2l.shape != p2l.shape:
        return p2l, phyrank
    num_layers, num_physical = p2l.shape
    assert num_physical % num_gpus == 0
    n = num_physical // num_gpus
    device = p2l.device
    num_logical = int(max(int(p2l.max()), int(old_p2l.max()))) + 1
    shape = (num_layers, num_gpus, n)

    old_l = old_p2l.view(shape).to(torch.int64)
    new_l = p2l.view(shape).to(torch.int64)
    rank_l = phyrank.view(shape)
    ar = torch.arange(n, device=device).expand(shape)
    absent = torch.full(shape, n, dtype=torch.int64, device=device)

    # Old slot each expert held on this rank; n means "was not here".
    pos = torch.full(
        (num_layers, num_gpus, num_logical), n, dtype=torch.int64, device=device
    )
    pos.scatter_reduce_(2, old_l, ar, reduce="amin", include_self=True)
    want = pos.gather(2, new_l)

    # An expert can hold two slots on a rank, so several entries may want the
    # same one; the lowest-indexed entry claims it.
    winner = torch.full(
        (num_layers, num_gpus, n + 1), n, dtype=torch.int64, device=device
    )
    winner.scatter_reduce_(2, want, ar, reduce="amin", include_self=True)
    keep = (want < n) & (winner.gather(2, want) == ar)
    claim = torch.where(keep, want, absent)

    # src[slot] = the entry that reclaimed it, -1 where nobody did.
    reclaimed = torch.full(
        (num_layers, num_gpus, n + 1), -1, dtype=torch.int64, device=device
    )
    reclaimed.scatter_(2, claim, ar)
    reclaimed = reclaimed[:, :, :n]

    # Experts arriving from another rank fill what is left. Unclaimed slots and
    # unkept entries come out in index order and are equal in number, so pairing
    # them position by position is a permutation by construction.
    free_slots = torch.argsort((reclaimed >= 0).to(torch.int8), dim=2, stable=True)
    free_entries = torch.argsort(keep.to(torch.int8), dim=2, stable=True)
    arrivals = torch.empty_like(want)
    arrivals.scatter_(2, free_slots, free_entries)

    src = torch.where(reclaimed >= 0, reclaimed, arrivals)
    return (
        new_l.gather(2, src).view(num_layers, num_physical).to(p2l.dtype),
        rank_l.gather(2, src).view(num_layers, num_physical),
    )


def _rebuild_placement_from_p2l(
    p2l_layer: torch.Tensor, num_logical: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reconstruct (p2l, phyrank, logcnt) from an existing physical->logical map,
    unchanged. Used by the biased sticky fast-path: returning the old p2l verbatim
    makes the new metadata identical to the live one, so migration planning sees a
    zero diff (no P2P). phyrank[slot] = the 0-based replica index of that slot's
    logical among its slots (order of appearance); logcnt[e] = #slots holding e."""
    lst = p2l_layer.tolist()
    dev = p2l_layer.device
    cnt = [0] * num_logical
    prank = [0] * len(lst)
    seen = [0] * num_logical
    for slot, lg in enumerate(lst):
        if lg < 0:
            prank[slot] = 0
            continue
        prank[slot] = seen[lg]
        seen[lg] += 1
        cnt[lg] += 1
    return (
        p2l_layer.clone(),
        torch.tensor(prank, dtype=torch.int32, device=dev),
        torch.tensor(cnt, dtype=torch.int32, device=dev),
    )


def _placement_biased(
    weight_l: torch.Tensor,
    num_physical: int,
    num_gpus: int,
    old_p2l_layer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Biased placement policy: spend the whole redundant-expert budget on FULLY
    replicating the top-K hottest logical experts onto ALL `num_gpus` GPUs (one
    replica per GPU), then fill remaining slots with cold experts via greedy LPT
    packing. K is derived from the redundant budget of THIS call context:
        K = (num_physical - num_logical) // num_gpus
    so the hierarchical path (called per-node with phy_per_node/gpus_per_node)
    naturally does WITHIN-NODE full replication (intra-node locality; inter-node
    traffic for hot experts unchanged). K<=0 (no budget) -> naive fallback.
    Top-K is read from the live per-layer load `weight_l` (online, no history).
    Returns (p2l[num_physical], phyrank[num_physical], logcnt[num_logical]).
    """
    num_logical = weight_l.numel()
    assert num_physical % num_gpus == 0
    phy_per_gpu = num_physical // num_gpus
    force_n = (num_physical - num_logical) // num_gpus
    if force_n <= 0:
        return _placement_naive(weight_l, num_physical, num_gpus)
    assert (
        0 < force_n <= phy_per_gpu
    ), f"force_n={force_n} must be in (0, {phy_per_gpu}]"
    w = weight_l.to(torch.float32).cpu().tolist()
    order = sorted(range(num_logical), key=lambda e: (-w[e], e))
    _new_hot_set = set(order[:force_n])
    # SHORTEST-PATH (sticky) fast-path: if the previous placement already fully
    # replicates EXACTLY this hot set, keep the entire old placement -- hot AND
    # cold -- untouched, so the migration diff is zero. Once the hot set is placed,
    # per-GPU balance is already ~optimal; re-packing cold on every rebalance churns
    # cold replicas for no real balancedness gain (that churn was the ~1.4-2.2s of
    # wasted migration per interval). We only rebuild when the hot set changes.
    if old_p2l_layer is not None:
        old_list = old_p2l_layer.tolist()
        old_counts: dict[int, int] = {}
        for _lg in old_list:
            if _lg >= 0:
                old_counts[_lg] = old_counts.get(_lg, 0) + 1
        old_hot_set = {e for e in old_list[:force_n] if e >= 0}
        if old_hot_set == _new_hot_set and all(
            old_counts.get(e, 0) == num_gpus for e in _new_hot_set
        ):
            return _rebuild_placement_from_p2l(old_p2l_layer, num_logical)
    # Select the top-K hot set by load, but place them into the hot slot block in
    # STABLE (expert-id) order rather than load-rank order. The hot block is fully
    # replicated to every GPU, so when the hot SET is unchanged between rebalances
    # (the common steady state), stable ordering keeps each hot expert in the same
    # physical slot on every rank -> the per-slot old==new check in migration
    # planning skips it -> no redundant re-migration of the hottest (highest-traffic)
    # experts. Load-rank ordering would permute the block on every load wiggle and
    # re-migrate all K replicas across all GPUs for nothing.
    hot_set = _new_hot_set
    hot = sorted(hot_set)
    cold = [e for e in range(num_logical) if e not in hot_set]

    cnt = [0] * num_logical
    for e in hot:
        cnt[e] = num_gpus
    cold_slots_total = (
        num_physical - force_n * num_gpus
    )  # = num_gpus*(phy_per_gpu-force_n)
    assert cold_slots_total >= len(cold), (
        f"not enough slots for cold experts: {cold_slots_total} < {len(cold)} "
        f"(reduce force_n or raise num_redundant)"
    )
    for e in cold:
        cnt[e] = 1
    extra = cold_slots_total - len(cold)
    for _ in range(extra):
        target = max(cold, key=lambda e: w[e] / cnt[e])
        cnt[target] += 1

    # Greedy LPT pack cold replicas onto GPUs, capacity = phy_per_gpu - force_n each.
    cap_cold = phy_per_gpu - force_n
    cold_items = []  # (per_replica_load, expert, replica_rank)
    for e in cold:
        per = w[e] / cnt[e] if cnt[e] > 0 else 0.0
        for r in range(cnt[e]):
            cold_items.append((per, e, r))
    cold_items.sort(key=lambda x: (-x[0], x[1], x[2]))
    gpu_load = [0.0] * num_gpus
    gpu_cnt = [0] * num_gpus
    gpu_cold: list[list[tuple[int, int]]] = [[] for _ in range(num_gpus)]
    for load, e, r in cold_items:
        best = min(
            (g for g in range(num_gpus) if gpu_cnt[g] < cap_cold),
            key=lambda g: (gpu_load[g], gpu_cnt[g], g),
        )
        gpu_cold[best].append((e, r))
        gpu_load[best] += load
        gpu_cnt[best] += 1

    p2l = [0] * num_physical
    prank = [0] * num_physical
    for g in range(num_gpus):
        base = g * phy_per_gpu
        for i, e in enumerate(hot):
            p2l[base + i] = e
            prank[base + i] = g  # g-th replica; cnt[e]=num_gpus so rank in [0,8)
        for j, (e, r) in enumerate(gpu_cold[g]):
            p2l[base + force_n + j] = e
            prank[base + force_n + j] = r

    dev = weight_l.device
    return (
        torch.tensor(p2l, dtype=torch.int32, device=dev),
        torch.tensor(prank, dtype=torch.int32, device=dev),
        torch.tensor(cnt, dtype=torch.int32, device=dev),
    )


def _placement_naive(
    weight_l: torch.Tensor,
    num_physical: int,
    num_gpus: int,
    old_p2l_layer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Naive placement policy (default): greedy per-replica-load replication
    (replicate_experts) + balanced_packing spread across GPUs — i.e. the same
    redundant budget spread thinly over the hottest experts. Contrast with
    `_placement_biased`. `old_p2l_layer` is accepted for a uniform policy
    signature but unused (naive has no sticky fast-path). Returns (p2l, phyrank,
    logcnt)."""
    _ = old_p2l_layer
    num_logical = weight_l.numel()
    phy2log, phyrank, logcnt = replicate_experts(
        weight_l.view(1, num_logical), num_physical
    )
    phy2log_l = phy2log[0].clone()
    phyrank_l = phyrank[0].clone()
    logcnt_l = logcnt[0].clone()
    # Step-3 pack physical slots onto GPUs (equal cardinality per GPU).
    per_phy_load = weight_l.to(torch.float32)[phy2log_l] / logcnt_l[phy2log_l].to(
        torch.float32
    )
    pack_idx, rank_in_pack = balanced_packing(per_phy_load.view(1, -1), num_gpus)
    pack_idx = pack_idx[0].to(torch.int64)
    rank_in_pack = rank_in_pack[0].to(torch.int64)
    phy_per_gpu = num_physical // num_gpus
    new_phy_index = pack_idx * phy_per_gpu + rank_in_pack
    reordered = torch.empty_like(phy2log_l)
    reordered_rank = torch.empty_like(phyrank_l)
    reordered[new_phy_index] = phy2log_l
    reordered_rank[new_phy_index] = phyrank_l
    return reordered, reordered_rank, logcnt_l


# Pluggable per-layer placement policies. A policy is a callable
#   (weight_l[num_logical], num_physical, num_gpus) -> (p2l, phyrank, logcnt).
# Policy name comes from EPLBConfig; `biased` derives its top-K from the
# redundant budget (num_redundant // num_gpus), no extra param.
_PLACEMENT_POLICIES = {"naive": _placement_naive, "biased": _placement_biased}


def resolve_placement_policy(name: str | None):
    """Return the per-layer placement callable for `name` (default naive)."""
    key = (name or "naive").lower().strip()
    if key not in _PLACEMENT_POLICIES:
        raise ValueError(
            f"unknown eplb placement_policy={name!r}; "
            f"choices={sorted(_PLACEMENT_POLICIES)}"
        )
    return _PLACEMENT_POLICIES[key]


class RebalancePolicy(PlacementPolicy):
    """`naive` / `biased`: a rebalance re-places every layer from the load
    window by `rebalance_experts`, with ``place_layer`` placing one layer, when
    the balancedness gate lets it."""

    def __init__(self, place_layer) -> None:
        self.place_layer = place_layer

    def plan(self, monitor: Any, ctx: PlanContext) -> PlacementPlan | None:
        logical_load = monitor.dump_global_logical_load()
        if logical_load is None:
            return None
        first_layer = ctx.moe_layers[min(ctx.moe_layers)]
        num_groups = int(first_layer.num_expert_group or 1)
        t0 = time.perf_counter()
        p2l, l2p, logcnt = rebalance_experts(
            logical_load,
            num_physical=ctx.live.num_physical_experts,
            num_groups=num_groups,
            num_nodes=ctx.num_nodes,
            num_gpus=ctx.live.ep_size,
            enable_hierarchical=(num_groups > 1 and ctx.num_nodes > 1),
            policy=self.place_layer,
            # Current live placement -> enables the biased sticky/shortest-path
            # fast-path: unchanged hot set => reuse old placement => zero migration.
            old_p2l=ctx.live.physical_to_logical_map,
        )
        return PlacementPlan(
            physical_to_logical=p2l,
            logical_to_physical=l2p,
            replica_count=logcnt,
            layer_ids=sorted(ctx.moe_layers),
            rearrange_ms=(time.perf_counter() - t0) * 1000.0,
            logical_load=logical_load,
        )


def make_placement_policy(
    name: str | None, slot_order: str = "none"
) -> PlacementPolicy:
    """The `PlacementPolicy` named by `EPLBConfig.placement_policy`, its
    slots within a GPU in `EPLBConfig.slot_order` (``"none"``: the policy's
    own order, the policy itself). `EPLBConfig` refuses an order with
    `swap`, which keeps its own."""
    if slot_order not in ("none", "remote_first"):
        raise ValueError(f"unknown eplb slot_order {slot_order!r}")
    if name == "swap":
        if slot_order != "none":
            raise ValueError("eplb slot_order needs 'naive' or 'biased', not 'swap'")
        return SwapPolicy()
    policy = RebalancePolicy(resolve_placement_policy(name))
    if slot_order == "remote_first":
        return SlotOrderPolicy(policy)
    return policy


def _rebalance_single_layer_global(
    weight_l: torch.Tensor,
    num_physical: int,
    num_gpus: int,
    policy=None,
    old_p2l_layer: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (physical_to_logical, physical_rank, logcnt) for one layer via the
    given placement policy callable (default: naive). `old_p2l_layer` is the layer's
    current placement, passed to policies with a sticky/shortest-path fast-path."""
    return (policy or _placement_naive)(weight_l, num_physical, num_gpus, old_p2l_layer)


def rebalance_experts(
    weight: torch.Tensor,
    *,
    num_physical: int,
    num_groups: int,
    num_nodes: int,
    num_gpus: int,
    enable_hierarchical: bool,
    policy=None,
    old_p2l: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Module-C entrypoint. `policy` is the per-layer placement callable
    (default naive); in the hierarchical path it is applied per-node so `biased`
    replicates within-node. `old_p2l` [num_layers, num_physical] is the current
    live placement; passed per-layer to policies for a sticky/shortest-path
    fast-path (flat/non-hierarchical path only; hierarchical recomputes fresh).

    Returns:
        physical_to_logical_map: [num_layers, num_physical] int32
        logical_to_physical_map: [num_layers, num_logical, cur] int32 (cur=max(logcnt))
        logcnt: [num_layers, num_logical] int32
    """
    assert weight.dim() == 2, "weight must be rank-2 [num_layers, num_logical]"
    num_layers, num_logical = weight.shape
    assert num_layers > 0 and num_logical > 0
    assert num_groups > 0 and num_nodes > 0 and num_gpus > 0
    assert num_physical % num_gpus == 0, "num_physical must be divisible by num_gpus"
    assert num_physical >= num_logical

    # Only naive leaves the within-rank slot free. `biased` pins the hot experts
    # to the front of each GPU's block in expert-id order precisely so repeated
    # rebalances reproduce the same placement, and reuses the live map verbatim
    # when the hot set holds; permuting its slots would fight that design.
    sticky_slots = policy is None or policy is _placement_naive

    p2l = torch.empty(
        (num_layers, num_physical), dtype=torch.int32, device=weight.device
    )
    phyrank = torch.empty(
        (num_layers, num_physical), dtype=torch.int32, device=weight.device
    )
    logcnt = torch.zeros(
        (num_layers, num_logical), dtype=torch.int32, device=weight.device
    )

    if not enable_hierarchical or num_groups == 1 or num_nodes == 1:
        for layer in range(num_layers):
            old_p2l_l = None if old_p2l is None else old_p2l[layer]
            p2l_l, rank_l, cnt_l = _rebalance_single_layer_global(
                weight[layer],
                num_physical,
                num_gpus,
                policy=policy,
                old_p2l_layer=old_p2l_l,
            )
            p2l[layer] = p2l_l
            phyrank[layer] = rank_l
            logcnt[layer] = cnt_l
        l2p = _build_logical_to_physical_map(
            p2l,
            phyrank,
            logcnt,
            old_p2l=old_p2l if sticky_slots else None,
            num_gpus=num_gpus,
        )
        return p2l, l2p, logcnt

    # Hierarchical path: group->node assignment, then node-local rebalance.
    # Router groups constrain only hierarchical placement. Flat, single-node
    # placement never reshapes logical experts by group, so it must also accept
    # a fused shared-expert tail (DSR1: 256 routed + 1 shared = 257 logical,
    # while n_group=8).
    assert num_logical % num_groups == 0, "num_logical must be divisible by num_groups"
    assert num_groups % num_nodes == 0, "num_groups must be divisible by num_nodes"
    assert num_gpus % num_nodes == 0, "num_gpus must be divisible by num_nodes"
    group_size = num_logical // num_groups
    groups_per_node = num_groups // num_nodes
    gpus_per_node = num_gpus // num_nodes
    phy_per_node = num_physical // num_nodes
    phy_per_gpu = num_physical // num_gpus

    for layer in range(num_layers):
        group_weight = weight[layer].view(num_groups, group_size).sum(dim=1).view(1, -1)
        group_to_node, _ = balanced_packing(group_weight, num_nodes)
        group_to_node = group_to_node[0]

        logical_ids_per_node = []
        for n in range(num_nodes):
            node_groups = [
                g for g in range(num_groups) if int(group_to_node[g].item()) == n
            ]
            # determinism in case of equal packing loads
            node_groups.sort()
            assert len(node_groups) == groups_per_node
            node_logical = []
            for g in node_groups:
                start = g * group_size
                node_logical.extend(range(start, start + group_size))
            logical_ids_per_node.append(node_logical)

        p2l_l = torch.empty((num_physical,), dtype=torch.int32, device=weight.device)
        phyrank_l = torch.empty(
            (num_physical,), dtype=torch.int32, device=weight.device
        )
        cnt_l = torch.zeros((num_logical,), dtype=torch.int32, device=weight.device)

        for node_id in range(num_nodes):
            node_logical_ids = logical_ids_per_node[node_id]
            node_weight = weight[layer, node_logical_ids]
            node_p2l_local, node_rank_local, node_cnt_local = (
                _rebalance_single_layer_global(
                    node_weight, phy_per_node, gpus_per_node, policy=policy
                )
            )
            node_global_logical = torch.tensor(
                node_logical_ids, dtype=torch.int64, device=weight.device
            )[node_p2l_local.to(torch.int64)].to(torch.int32)
            for e_local, e_global in enumerate(node_logical_ids):
                cnt_l[e_global] = node_cnt_local[e_local]

            # Map node-local physical index to global physical index.
            local_gpu = torch.div(
                torch.arange(phy_per_node, device=weight.device),
                phy_per_gpu,
                rounding_mode="floor",
            )
            local_rank = torch.remainder(
                torch.arange(phy_per_node, device=weight.device), phy_per_gpu
            )
            global_gpu = node_id * gpus_per_node + local_gpu
            global_phy = global_gpu * phy_per_gpu + local_rank
            p2l_l[global_phy.to(torch.int64)] = node_global_logical
            phyrank_l[global_phy.to(torch.int64)] = node_rank_local

        p2l[layer] = p2l_l
        phyrank[layer] = phyrank_l
        logcnt[layer] = cnt_l

    l2p = _build_logical_to_physical_map(
        p2l,
        phyrank,
        logcnt,
        old_p2l=old_p2l if sticky_slots else None,
        num_gpus=num_gpus,
    )
    return p2l, l2p, logcnt


def _pad_logical_to_physical(
    l2p_var: torch.Tensor, max_num_replicas: int
) -> torch.Tensor:
    """Pad module-C's variable-width [L, Lg, cur] map to fixed [L, Lg, R]."""
    num_layers, num_logical, cur = l2p_var.shape
    assert (
        cur <= max_num_replicas
    ), f"cur={cur} exceeds max_num_replicas={max_num_replicas}"
    out = torch.full(
        (num_layers, num_logical, max_num_replicas),
        -1,
        dtype=torch.int32,
        device=l2p_var.device,
    )
    out[:, :, :cur] = l2p_var.to(torch.int32)
    return out


def _build_expert_map(
    *,
    num_layers: int,
    num_physical: int,
    num_local_physical: int,
    ep_rank: int,
    device: torch.device,
) -> torch.Tensor:
    """Per-rank physical-slot -> local index map ([L, P], -1 if not on this rank).

    Physical slots are packed contiguously onto GPUs by module-C, so a rank owns
    the contiguous block [ep_rank*num_local, (ep_rank+1)*num_local); this map is
    layer-invariant but stored per-layer for uniform in-place commit.
    """
    expert_map = torch.full(
        (num_layers, num_physical), -1, dtype=torch.int32, device=device
    )
    base = ep_rank * num_local_physical
    local_ids = torch.arange(num_local_physical, dtype=torch.int32, device=device)
    expert_map[:, base : base + num_local_physical] = local_ids.unsqueeze(0).expand(
        num_layers, -1
    )
    return expert_map


def _build_rank_dispatch_map(
    *,
    logical_to_physical_map: torch.Tensor,
    logical_replica_count: torch.Tensor,
    num_local_physical: int,
    ep_rank: int,
) -> torch.Tensor:
    """Per-rank locality choice ([L, Lg] -> physical slot id, or -1 sentinel).

    For each logical expert this rank picks the physical replica owned by THIS
    rank if one exists (local, no cross-GPU dispatch cost). If NO replica is
    local, emits -1 as a "forced-remote" sentinel: the dispatch path then spreads
    this rank's tokens for that expert across the remote replicas at TOKEN
    granularity (hash(token_idx) % replica_count) rather than collapsing them all
    onto a single replica. This preserves locality where available (e.g. biased
    full replication -> every rank has a local replica -> always local) while
    balancing load across replicas in the forced-remote (partial replication)
    case. Consumers (the dispatch Triton kernels and the torch fallback) MUST
    handle the -1 sentinel; -1 never reaches the model as a physical id.
    """
    num_layers, num_logical, _ = logical_to_physical_map.shape
    device = logical_to_physical_map.device
    l2p_rows = logical_to_physical_map.cpu().tolist()
    cnt_rows = logical_replica_count.cpu().tolist()
    out_rows: list[list[int]] = []
    for layer in range(num_layers):
        l2p_l = l2p_rows[layer]
        cnt_l = cnt_rows[layer]
        row = [0] * num_logical
        for e in range(num_logical):
            cnt = cnt_l[e]
            assert cnt >= 1, "every logical expert must have >= 1 replica"
            reps = l2p_l[e]
            chosen = -1
            for i in range(cnt):
                p = reps[i]
                if p // num_local_physical == ep_rank:
                    chosen = p
                    break
            # chosen < 0 => no local replica: keep the -1 sentinel so the
            # dispatch path spreads tokens across remote replicas per token.
            row[e] = chosen
        out_rows.append(row)
    return torch.tensor(out_rows, dtype=torch.int32, device=device)


@dataclass
class ExpertLocationMetadata:
    """Central EPLB shared state: physical/logical placement maps.

    Base maps (module-C output, deterministic & identical across ranks):
      - physical_to_logical_map [L, P]        physical slot -> logical expert
      - logical_to_physical_map [L, Lg, R]    logical -> physical replicas (-1 padded to R)
      - logical_replica_count   [L, Lg]       replicas per logical (<= R)
    Per-rank derived maps (base maps + EP topology):
      - expert_map                            [L, P]  physical slot -> local index (-1 non-local)
      - logical_to_rank_dispatch_physical_map [L, Lg] this rank's chosen replica per logical

    Not all per-rank maps are dynamic. `logical_to_rank_dispatch_physical_map`
    changes every rebalance (which replica each logical dispatches to). But
    `expert_map` encodes physical-slot OWNERSHIP -- a function of ep_rank +
    budget (see `_build_expert_map`), fixed at init and independent of the load
    placement. It is therefore INVARIANT across rebalances: built once, consumed
    by `_bind_layer_expert_maps` (which seeds the layer's runtime expert_map /
    expert_mask, mask == `expert_map > -1`) and the loader consistency check, and
    NOT re-committed by `update()` (see its docstring). The layer's derived
    expert_mask lives only on the layer; it is likewise invariant.

    R = max_num_replicas is the init-fixed budget (num_redundant + 1); tensors keep
    fixed addresses so `update` can write in place (copy_) under cudagraph capture.
    """

    num_layers: int
    num_logical_experts: int
    num_physical_experts: int
    max_num_replicas: int
    ep_size: int
    ep_rank: int
    num_local_physical_experts: int
    physical_to_logical_map: torch.Tensor
    logical_to_physical_map: torch.Tensor
    logical_replica_count: torch.Tensor
    expert_map: torch.Tensor
    logical_to_rank_dispatch_physical_map: torch.Tensor

    def __post_init__(self) -> None:
        L, P = self.num_layers, self.num_physical_experts
        Lg, R = self.num_logical_experts, self.max_num_replicas
        assert self.physical_to_logical_map.shape == (L, P)
        assert self.logical_to_physical_map.shape == (L, Lg, R)
        assert self.logical_replica_count.shape == (L, Lg)
        assert self.expert_map.shape == (L, P)
        assert self.logical_to_rank_dispatch_physical_map.shape == (L, Lg)
        assert P == self.ep_size * self.num_local_physical_experts

    @classmethod
    def from_rebalance_result(
        cls,
        *,
        physical_to_logical_map: torch.Tensor,
        logical_to_physical_map: torch.Tensor,
        logical_replica_count: torch.Tensor,
        ep_size: int,
        ep_rank: int,
        max_num_replicas: int,
    ) -> ExpertLocationMetadata:
        """Assemble metadata from module-C output (pad + derive per-rank maps)."""
        num_layers, num_physical = physical_to_logical_map.shape
        _, num_logical = logical_replica_count.shape
        assert num_physical % ep_size == 0, "num_physical must be divisible by ep_size"
        num_local = num_physical // ep_size
        l2p_padded = _pad_logical_to_physical(logical_to_physical_map, max_num_replicas)
        expert_map = _build_expert_map(
            num_layers=num_layers,
            num_physical=num_physical,
            num_local_physical=num_local,
            ep_rank=ep_rank,
            device=physical_to_logical_map.device,
        )
        dispatch = _build_rank_dispatch_map(
            logical_to_physical_map=l2p_padded,
            logical_replica_count=logical_replica_count,
            num_local_physical=num_local,
            ep_rank=ep_rank,
        )
        return cls(
            num_layers=num_layers,
            num_logical_experts=num_logical,
            num_physical_experts=num_physical,
            max_num_replicas=max_num_replicas,
            ep_size=ep_size,
            ep_rank=ep_rank,
            num_local_physical_experts=num_local,
            physical_to_logical_map=physical_to_logical_map.contiguous().to(
                torch.int32
            ),
            logical_to_physical_map=l2p_padded,
            logical_replica_count=logical_replica_count.contiguous().to(torch.int32),
            expert_map=expert_map,
            logical_to_rank_dispatch_physical_map=dispatch,
        )

    @classmethod
    def from_trivial(
        cls,
        *,
        num_layers: int,
        num_logical_experts: int,
        num_physical_experts: int | None = None,
        ep_size: int,
        ep_rank: int,
        device: torch.device | None = None,
    ) -> ExpertLocationMetadata:
        """Initial placement following the SGLang/vllm convention.

        Physical slot i maps to logical expert i % num_logical_experts.
        Redundant slots are assigned valid logical experts immediately (no -1
        cold-start gap), matching the round-robin used by both SGLang
        (init_trivial) and vllm (build_initial_global_physical_to_logical_map).
        """
        dev = device if device is not None else torch.device("cpu")
        num_physical = (
            num_logical_experts
            if num_physical_experts is None
            else int(num_physical_experts)
        )
        assert num_physical >= num_logical_experts
        num_redundant = num_physical - num_logical_experts

        # p2l: slot i → logical i % num_logical (round-robin)
        p2l = (
            torch.arange(num_physical, dtype=torch.int32, device=dev)
            .remainder(num_logical_experts)
            .unsqueeze(0)
            .expand(num_layers, -1)
            .contiguous()
        )

        # logcnt: first num_redundant experts get 2 replicas, rest get 1
        logcnt = torch.ones(
            (num_layers, num_logical_experts), dtype=torch.int32, device=dev
        )
        if num_redundant > 0:
            logcnt[:, :num_redundant] = 2

        # l2p: [num_layers, num_logical, actual_max_replicas]
        # slot e → expert e (primary); slot e+num_logical → expert e (redundant, if e < num_redundant)
        actual_max = 2 if num_redundant > 0 else 1
        l2p = torch.full(
            (num_layers, num_logical_experts, actual_max),
            -1,
            dtype=torch.int32,
            device=dev,
        )
        l2p[:, :, 0] = (
            torch.arange(num_logical_experts, dtype=torch.int32, device=dev)
            .unsqueeze(0)
            .expand(num_layers, -1)
        )
        if num_redundant > 0:
            extra = torch.arange(
                num_logical_experts,
                num_logical_experts + num_redundant,
                dtype=torch.int32,
                device=dev,
            )
            l2p[:, :num_redundant, 1] = extra.unsqueeze(0).expand(num_layers, -1)

        return cls.from_rebalance_result(
            physical_to_logical_map=p2l,
            logical_to_physical_map=l2p,
            logical_replica_count=logcnt,
            ep_size=ep_size,
            ep_rank=ep_rank,
            max_num_replicas=num_redundant + 1,
        )

    def assert_expert_map_unchanged(
        self,
        other: ExpertLocationMetadata,
        layer_ids: list[int] | None = None,
    ) -> None:
        """Verify per-rank slot ownership (`expert_map`) did not drift.

        ``expert_map`` lives on the model device, so ``torch.equal`` performs a
        D2H sync on the active stream. Callers committing one layer at a time
        (especially async EPLB) should call this once per rebalance at plan
        time and pass ``check_expert_map=False`` to ``update()`` to avoid
        draining the main compute stream on every layer commit.
        """
        if layer_ids is None:
            matches = torch.equal(self.expert_map, other.expert_map)
        elif not layer_ids:
            return
        elif len(layer_ids) == 1:
            lid = layer_ids[0]
            matches = torch.equal(self.expert_map[lid], other.expert_map[lid])
        elif (
            len(layer_ids) == self.num_layers and len(set(layer_ids)) == self.num_layers
        ):
            matches = torch.equal(self.expert_map, other.expert_map)
        else:
            matches = torch.equal(
                self.expert_map[layer_ids], other.expert_map[layer_ids]
            )
        assert matches, (
            "expert_map changed across rebalance, but slot ownership is "
            "assumed invariant. Placement likely became dynamic -- re-enable "
            "the layer expert_map/mask refresh and commit expert_map here."
        )

    def update(
        self,
        other: ExpertLocationMetadata,
        layer_ids: list[int],
        *,
        check_expert_map: bool = True,
    ) -> None:
        """In-place atomic commit of the placement-dependent maps for the given
        layers (module-E §5).

        Same-shape copy_ into fixed-address live tensors (cudagraph-safe). Both
        metas must share num_logical / num_physical / max_num_replicas / ep_rank.

        `expert_map` is deliberately NOT committed here. It encodes physical-slot
        OWNERSHIP (which contiguous slot block this rank owns + its local buffer
        index), a function of ep_rank + budget that is fixed at init and
        independent of the load placement -- so it never changes across a
        rebalance (see `_build_expert_map`). It is built once and consumed by
        `_bind_layer_expert_maps` / the loader check; the layer runtime buffers
        (`layer.expert_map` / `layer.expert_mask`, mask == `expert_map > -1`) are
        seeded there once and need no per-rebalance refresh. The assert below
        pins that invariant: if a future placement policy ever reassigns slot
        ownership, it fires here instead of silently serving a stale map/mask --
        at which point the layer-side refresh (removed for this reason) must come
        back and `expert_map` must be committed again.
        """
        assert (
            self.max_num_replicas == other.max_num_replicas
        ), "max_num_replicas budget mismatch (live vs new)"
        assert self.physical_to_logical_map.shape == other.physical_to_logical_map.shape
        assert self.logical_to_physical_map.shape == other.logical_to_physical_map.shape
        assert self.ep_rank == other.ep_rank, "per-rank maps must be same rank"
        if check_expert_map:
            self.assert_expert_map_unchanged(other, layer_ids)
        for layer_id in layer_ids:
            self.physical_to_logical_map[layer_id].copy_(
                other.physical_to_logical_map[layer_id]
            )
            self.logical_to_physical_map[layer_id].copy_(
                other.logical_to_physical_map[layer_id]
            )
            self.logical_replica_count[layer_id].copy_(
                other.logical_replica_count[layer_id]
            )
            self.logical_to_rank_dispatch_physical_map[layer_id].copy_(
                other.logical_to_rank_dispatch_physical_map[layer_id]
            )


def _assign_sender_for_receiver(
    ranks_to_send: list[int], ranks_to_recv: list[int], recv_rank: int
) -> int:
    """Deterministic recv->sender mapping aligned with the design doc contract."""
    assert len(ranks_to_send) > 0, "ranks_to_send must be non-empty"
    assert recv_rank in ranks_to_recv, "recv_rank must exist in ranks_to_recv"
    n_send = len(ranks_to_send)
    n_recv = len(ranks_to_recv)
    base = n_recv // n_send
    recv_pos = ranks_to_recv.index(recv_rank)
    if base > 0:
        # Block-assign the first base*n_send receivers (base each), then hand the
        # remaining receivers to senders 0, 1, ... one apiece (max-min <= 1).
        cut = base * n_send
        if recv_pos < cut:
            return ranks_to_send[recv_pos // base]
        return ranks_to_send[recv_pos - cut]
    # n_recv < n_send: each receiver takes a distinct sender.
    return ranks_to_send[recv_pos]


def _select_source_rank_for_receiver(
    *,
    ranks_to_send: list[int],
    ranks_to_recv: list[int],
    recv_rank: int,
    num_gpu_per_node: int,
) -> int:
    """Node-aware deterministic source selection.

    Prefer same-node senders when available; otherwise fallback to global senders.
    Send/recv sides both call this function to keep pairwise symmetry.
    """
    assert num_gpu_per_node > 0
    recv_node = recv_rank // num_gpu_per_node
    same_node_senders = [
        r for r in ranks_to_send if (r // num_gpu_per_node) == recv_node
    ]
    if len(same_node_senders) > 0:
        same_node_recvs = [
            r for r in ranks_to_recv if (r // num_gpu_per_node) == recv_node
        ]
        return _assign_sender_for_receiver(
            same_node_senders, same_node_recvs, recv_rank
        )
    return _assign_sender_for_receiver(ranks_to_send, ranks_to_recv, recv_rank)


def _plan_single_layer_migration(
    *,
    old_p2l_layer: torch.Tensor,
    new_p2l_layer: torch.Tensor,
    num_local_physical_experts: int,
    num_gpu_per_node: int,
    rank: int,
    world_size: int,
) -> tuple[BufferCopyPlan, list[_LocalCopyAction], list[_P2PAction], list[_P2PAction]]:
    """Plan local copies + send/recv P2P actions for one layer."""
    assert old_p2l_layer.dim() == 1 and new_p2l_layer.dim() == 1
    assert old_p2l_layer.shape == new_p2l_layer.shape
    num_physical = old_p2l_layer.numel()
    assert world_size > 0
    assert num_local_physical_experts > 0
    assert num_physical == world_size * num_local_physical_experts
    assert num_gpu_per_node > 0 and world_size % num_gpu_per_node == 0
    # Convert index tensors to Python lists once: planning does many per-element
    # reads; each tensor.item() carries dispatch overhead (a GPU sync if on device).
    # vllm does the same with .cpu().numpy().
    old_list = old_p2l_layer.tolist()
    new_list = new_p2l_layer.tolist()
    base = rank * num_local_physical_experts
    old_local = old_list[base : base + num_local_physical_experts]
    new_local = new_list[base : base + num_local_physical_experts]

    # old holders: logical -> ranks that currently own it
    holders_by_logical: dict[int, list[int]] = {}
    holder_seen_by_logical: dict[int, set[int]] = {}
    src_slot_by_rank_logical: dict[tuple[int, int], int] = {}
    for gslot in range(num_physical):
        logical = old_list[gslot]
        if logical < 0:
            continue
        r = gslot // num_local_physical_experts
        if logical not in holders_by_logical:
            holders_by_logical[logical] = []
            holder_seen_by_logical[logical] = set()
        if r not in holder_seen_by_logical[logical]:
            holders_by_logical[logical].append(r)
            holder_seen_by_logical[logical].add(r)
        key = (r, logical)
        if key not in src_slot_by_rank_logical:
            src_slot_by_rank_logical[key] = gslot % num_local_physical_experts

    # local old slots by logical
    local_old_slots_by_logical: dict[int, list[int]] = {}
    for lslot in range(num_local_physical_experts):
        logical = old_local[lslot]
        if logical < 0:
            continue
        local_old_slots_by_logical.setdefault(logical, []).append(lslot)

    # ranks that need remote receive for each logical
    recv_ranks_by_logical: dict[int, list[int]] = {}
    for r in range(world_size):
        rbase = r * num_local_physical_experts
        old_r = old_list[rbase : rbase + num_local_physical_experts]
        new_r = new_list[rbase : rbase + num_local_physical_experts]
        old_set = {x for x in old_r if x >= 0}
        new_set = {x for x in new_r if x >= 0}
        for logical in sorted(new_set):
            if logical not in old_set:
                recv_ranks_by_logical.setdefault(logical, []).append(r)

    buffer_copy_plan: BufferCopyPlan = []
    local_copy_actions: list[_LocalCopyAction] = []
    recv_actions: list[_P2PAction] = []
    send_actions: list[_P2PAction] = []
    primary_dst_by_logical: dict[int, int] = {}

    for dst in range(num_local_physical_experts):
        old_logical = old_local[dst]
        new_logical = new_local[dst]
        if old_logical == new_logical:
            continue  # unchanged

        if new_logical in primary_dst_by_logical:
            buffer_copy_plan.append((primary_dst_by_logical[new_logical], dst))
            continue  # free-rider

        local_sources = local_old_slots_by_logical.get(new_logical, [])
        if len(local_sources) > 0:
            src = local_sources[0]
            local_copy_actions.append(_LocalCopyAction(src_slot=src, dst_slot=dst))
            buffer_copy_plan.append((dst, dst))
            primary_dst_by_logical[new_logical] = dst
            continue

        ranks_to_send = holders_by_logical.get(new_logical, [])
        ranks_to_recv = recv_ranks_by_logical.get(new_logical, [])
        assert (
            len(ranks_to_send) > 0
        ), f"no sender rank found for logical expert {new_logical}"
        assert (
            rank in ranks_to_recv
        ), f"rank={rank} expects remote logical expert {new_logical}, but not in recv set"
        src_rank = _select_source_rank_for_receiver(
            ranks_to_send=ranks_to_send,
            ranks_to_recv=ranks_to_recv,
            recv_rank=rank,
            num_gpu_per_node=num_gpu_per_node,
        )

        recv_actions.append(
            _P2PAction(
                logical_expert_id=new_logical,
                peer_rank=src_rank,
                local_slot=dst,
            )
        )
        buffer_copy_plan.append((dst, dst))
        primary_dst_by_logical[new_logical] = dst

    # Add send actions for any recv rank this rank is assigned to serve.
    for logical, ranks_to_recv in recv_ranks_by_logical.items():
        ranks_to_send = holders_by_logical.get(logical, [])
        if rank not in ranks_to_send:
            continue
        src_slot = src_slot_by_rank_logical[(rank, logical)]
        for recv_rank in ranks_to_recv:
            assigned = _select_source_rank_for_receiver(
                ranks_to_send=ranks_to_send,
                ranks_to_recv=ranks_to_recv,
                recv_rank=recv_rank,
                num_gpu_per_node=num_gpu_per_node,
            )
            if assigned != rank:
                continue
            # same-rank "send" is impossible here because recv ranks are remote-only.
            if recv_rank == rank:
                continue
            send_actions.append(
                _P2PAction(
                    logical_expert_id=logical,
                    peer_rank=recv_rank,
                    local_slot=src_slot,
                )
            )

    return buffer_copy_plan, local_copy_actions, send_actions, recv_actions


def _compute_recv_rows_by_rank(
    old_list: list[int],
    new_list: list[int],
    num_local_physical_experts: int,
    world_size: int,
) -> list[dict[int, int]]:
    """For every rank ``r``, map each remotely received ``logical_expert_id``
    to the primary ``dst_slot`` in ``r``'s receive buffer.

    Matches the exact slot assignment in ``_plan_single_layer_migration``:
    a rank remotely receives ``logical`` iff ``logical`` appears in ``new_r``
    but not in ``old_r``, and its primary slot is the first ``dst`` in
    ``0..num_local-1`` where ``new_r[dst] == logical``.
    """
    recv_rows: list[dict[int, int]] = []
    for r in range(world_size):
        rbase = r * num_local_physical_experts
        old_r = old_list[rbase : rbase + num_local_physical_experts]
        new_r = new_list[rbase : rbase + num_local_physical_experts]
        old_set = {x for x in old_r if x >= 0}
        slots: dict[int, int] = {}
        for dst, logical in enumerate(new_r):
            if logical >= 0 and logical not in old_set and logical not in slots:
                slots[logical] = dst
        recv_rows.append(slots)
    return recv_rows


def collect_expert_views(layer: Any, num_local: int) -> list[torch.Tensor]:
    """Expert-major ``[num_local, ...]`` views of a layer's standard MoE tensors."""
    names = (
        "w13_weight",
        "w2_weight",
        "w13_weight_scale",
        "w2_weight_scale",
        "w13_input_scale",
        "w2_input_scale",
        "w13_bias",
        "w2_bias",
    )
    # Infer the per-rank expert count from a reliable per-expert weight tensor
    # (w13/w2_weight have dim0 == #experts on this rank). Shuffled FP4 scales
    # are FLATTENED to [#experts * per_expert_rows, K] (expert-contiguous), so
    # they must be reshaped back to per-expert [#experts, N, K] before per-slot
    # migration — otherwise `tensor[:num_local]` slices raw rows (a fraction of
    # one expert) and migration moves the wrong scale bytes → relocated experts
    # get mismatched scales → wrong FP4 dequant → accuracy loss (no crash).
    ref_experts = None
    for _nm in ("w13_weight", "w2_weight"):
        _t = getattr(layer, _nm, None)
        if isinstance(_t, torch.Tensor) and _t.dim() > 0:
            ref_experts = int(_t.shape[0])
            break
    tensors: list[torch.Tensor] = []
    for name in names:
        tensor = getattr(layer, name, None)
        if not (isinstance(tensor, torch.Tensor) and tensor.dim() > 0):
            continue
        d0 = int(tensor.shape[0])
        if ref_experts is not None and d0 == ref_experts:
            per_expert = tensor
        elif ref_experts is not None and d0 > ref_experts and d0 % ref_experts == 0:
            if not tensor.is_contiguous():
                raise RuntimeError(
                    "EPLB cannot migrate flattened per-expert tensor "
                    f"{name!r}: expected contiguous storage so the "
                    "per-expert view aliases the live weight buffer, got "
                    f"shape={tuple(tensor.shape)} stride={tuple(tensor.stride())}."
                )
            # Flattened [#experts * N, ...] -> per-expert view
            # [#experts, N, ...]. view() is intentional: migration copy_
            # must update the live tensor storage the kernel reads, not a
            # reshape-created temporary copy.
            per_expert = tensor.view(ref_experts, d0 // ref_experts, *tensor.shape[1:])
        else:
            # Not per-expert mappable (e.g. global/per-tensor scalar). Skip —
            # such tensors are not relocated with experts.
            continue
        if int(per_expert.shape[0]) >= num_local:
            tensors.append(per_expert[:num_local])
    return tensors


class ExpertSlots(list):
    """One layer's live expert-major tensors and how to copy/write a slot.

    Ranks exchange a slot as ``copy`` writes it; by default slot ``i`` of a
    tensor is ``tensor[i]``, sent as is. A subclass whose live layout scatters
    a slot (IOD placement) sets ``is_staged``: it sends a slot from ``staging``,
    one layer of send buffers ``bind_staging`` gives the placement's layers.
    """

    is_staged = False
    staging: list[torch.Tensor] | None = None

    def copy(self, slot: int, out: list[torch.Tensor]) -> None:
        for w, o in zip(self, out, strict=True):
            o.copy_(w[slot])

    def send(self, slot: int) -> list[torch.Tensor]:
        """Tensors holding ``slot`` for the communicator, valid until it
        executes this layer."""
        if not self.is_staged:
            return [w[slot] for w in self]
        out = [s[slot] for s in self.staging]
        self.copy(slot, out)
        return out

    def write(self, dst: slice, src: list[torch.Tensor]) -> None:
        for w, s in zip(self, src, strict=True):
            w[dst].copy_(s)


def bind_staging(weights: dict[int, ExpertSlots]) -> list[torch.Tensor] | None:
    """One layer of send buffers shared by the staged layers of a placement
    (layers migrate one at a time), or None when no layer is staged."""
    if not any(w.is_staged for w in weights.values()):
        return None
    staging = [torch.empty_like(t) for t in weights[min(weights)]]
    for w in weights.values():
        if w.is_staged:
            w.staging = staging
    return staging


def _as_slots(weights: list[torch.Tensor]) -> ExpertSlots:
    return weights if isinstance(weights, ExpertSlots) else ExpertSlots(weights)


def _migrate_single_layer(
    routed_experts_weights: list[torch.Tensor],
    temp_buffers: list[torch.Tensor],
    old_p2l_layer: torch.Tensor,
    new_p2l_layer: torch.Tensor,
    num_local_physical_experts: int,
    num_gpu_per_node: int,
    rank: int,
    world_size: int,
    num_logical_experts: int,
    cuda_stream: torch.cuda.Stream | None = None,
    *,
    communicator: EplbCommunicator,
) -> BufferCopyPlan:
    """Migrate one layer into temp buffers over ``communicator`` and return
    BufferCopyPlan for module-E."""
    assert len(routed_experts_weights) == len(temp_buffers)
    if len(routed_experts_weights) == 0:
        return []
    for w, b in zip(routed_experts_weights, temp_buffers):
        assert w.shape[0] == num_local_physical_experts
        assert b.shape[0] == num_local_physical_experts

    buffer_copy_plan, local_copy_actions, send_actions, recv_actions = (
        _plan_single_layer_migration(
            old_p2l_layer=old_p2l_layer,
            new_p2l_layer=new_p2l_layer,
            num_local_physical_experts=num_local_physical_experts,
            num_gpu_per_node=num_gpu_per_node,
            rank=rank,
            world_size=world_size,
        )
    )

    stream_ctx = (
        torch.cuda.stream(cuda_stream) if cuda_stream is not None else nullcontext()
    )
    # Local copy path (case-2) must run on the same stream as P2P + commit.
    slots = _as_slots(routed_experts_weights)
    sent: dict[int, list[torch.Tensor]] = {}
    with stream_ctx:
        for action in local_copy_actions:
            slots.copy(action.src_slot, [b[action.dst_slot] for b in temp_buffers])
        for action in send_actions:
            if action.local_slot not in sent:
                sent[action.local_slot] = slots.send(action.local_slot)
    sends = [sent[action.local_slot] for action in send_actions]

    # P2P (case-4/5).
    recv_rows_by_rank = (
        _compute_recv_rows_by_rank(
            old_p2l_layer.tolist(),
            new_p2l_layer.tolist(),
            num_local_physical_experts,
            world_size,
        )
        if communicator.needs_recv_rows
        else None
    )
    communicator.set_stream(cuda_stream)
    communicator.set_transfer_context(
        num_logical_experts=num_logical_experts, recv_rows_by_rank=recv_rows_by_rank
    )
    for action, tensors in zip(send_actions, sends):
        communicator.add_send(
            tensors,
            action.peer_rank,
            action.logical_expert_id,
            action.local_slot,
        )
    for action in recv_actions:
        communicator.add_recv(
            [b[action.local_slot] for b in temp_buffers],
            action.peer_rank,
            action.logical_expert_id,
            action.local_slot,
        )
    # Always execute collectively so CPU barriers stay matched across ranks
    # even when this rank has zero sends/recvs for this layer.
    communicator.execute()
    return buffer_copy_plan


def migrate_experts_chunk(
    layer_ids: list[int],
    old_meta: Any,
    new_meta: Any,
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
    temp_buffers: list[torch.Tensor],
    nnodes: int,
    rank: int,
    cuda_stream: torch.cuda.Stream | None = None,
    *,
    communicator: EplbCommunicator,
) -> dict[int, BufferCopyPlan]:
    """Chunk-level D entrypoint: fill temp buffers and return per-layer plans."""
    assert nnodes > 0
    # num_logical is uniform across layers; read it once from metadata instead of
    # a per-layer `old_p2l_layer.max().item()` (a GPU->CPU sync that, on a busy
    # default stream, blocks until the whole forward backlog drains).
    num_logical_experts = int(old_meta.num_logical_experts)
    plans: dict[int, BufferCopyPlan] = {}
    for layer_id in layer_ids:
        old_p2l_layer = old_meta.physical_to_logical_map[layer_id]
        new_p2l_layer = new_meta.physical_to_logical_map[layer_id]
        num_physical = old_p2l_layer.numel()
        assert num_physical == new_p2l_layer.numel()
        assert num_physical % nnodes == 0
        routed_weights = expert_weights_of_layer[layer_id]
        assert len(routed_weights) == len(temp_buffers)
        num_local_physical = int(routed_weights[0].shape[0])
        world_size = num_physical // num_local_physical
        assert world_size % nnodes == 0
        num_gpu_per_node = world_size // nnodes
        plans[layer_id] = _migrate_single_layer(
            routed_experts_weights=routed_weights,
            temp_buffers=temp_buffers,
            old_p2l_layer=old_p2l_layer,
            new_p2l_layer=new_p2l_layer,
            num_local_physical_experts=num_local_physical,
            num_gpu_per_node=num_gpu_per_node,
            rank=rank,
            world_size=world_size,
            num_logical_experts=num_logical_experts,
            cuda_stream=cuda_stream,
            communicator=communicator,
        )
    return plans


def move_from_buffer(
    plan: BufferCopyPlan,
    temp_buffers: list[torch.Tensor],
    expert_weights: list[torch.Tensor],
    cuda_stream: torch.cuda.Stream | None = None,
) -> None:
    assert len(temp_buffers) == len(expert_weights)
    if len(temp_buffers) == 0:
        return
    num_slots = int(temp_buffers[0].shape[0])
    for b, w in zip(temp_buffers, expert_weights):
        assert b.shape[0] == num_slots
        assert w.shape[0] == num_slots
    # Coalesce consecutive (src_slot, dst_slot) pairs into contiguous slice
    # copies so a full-layer commit issues O(num_tensors) bulk D2D copies
    # instead of O(num_slots * num_tensors) individual hipMemcpyAsync calls.
    runs: list[tuple[int, int, int]] = []
    for src_slot, dst_slot in plan:
        assert 0 <= src_slot < num_slots
        assert 0 <= dst_slot < num_slots
        if (
            runs
            and src_slot == runs[-1][0] + runs[-1][2]
            and dst_slot == runs[-1][1] + runs[-1][2]
        ):
            s0, d0, length = runs[-1]
            runs[-1] = (s0, d0, length + 1)
        else:
            runs.append((src_slot, dst_slot, 1))
    stream_ctx = (
        torch.cuda.stream(cuda_stream) if cuda_stream is not None else nullcontext()
    )
    slots = _as_slots(expert_weights)
    with stream_ctx:
        for src_start, dst_start, length in runs:
            # Writes in place: fixed tensor addresses for cudagraph compatibility.
            slots.write(
                slice(dst_start, dst_start + length),
                [b[src_start : src_start + length] for b in temp_buffers],
            )


def commit_layer(
    plan: BufferCopyPlan,
    temp_buffers: list[torch.Tensor],
    expert_weights: list[torch.Tensor],
    live_meta: Any,
    new_meta: Any,
    layer_id: int,
    cuda_stream: torch.cuda.Stream | None = None,
    *,
    check_expert_map: bool = True,
) -> None:
    """Module-E single-layer atomic commit: temp->weight then metadata update."""
    stream_ctx = (
        torch.cuda.stream(cuda_stream) if cuda_stream is not None else nullcontext()
    )
    with stream_ctx:
        move_from_buffer(plan, temp_buffers, expert_weights, cuda_stream=None)
        # Metadata owns in-place update of all coupled maps for this layer.
        live_meta.update(new_meta, [layer_id], check_expert_map=check_expert_map)


def commit_experts_chunk(
    *,
    layer_ids: list[int],
    plans: dict[int, BufferCopyPlan],
    temp_buffers: list[torch.Tensor],
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
    live_meta: Any,
    new_meta: Any,
    cuda_stream: torch.cuda.Stream | None = None,
) -> None:
    """Module-E explicit chunk orchestration driven by upper-layer plans."""
    for layer_id in layer_ids:
        plan = plans[layer_id]
        expert_weights = expert_weights_of_layer[layer_id]
        commit_layer(
            plan=plan,
            temp_buffers=temp_buffers,
            expert_weights=expert_weights,
            live_meta=live_meta,
            new_meta=new_meta,
            layer_id=layer_id,
            cuda_stream=cuda_stream,
        )


def migrate_and_commit_chunk(
    *,
    layer_ids: list[int],
    old_meta: Any,
    new_meta: Any,
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
    temp_buffers: list[torch.Tensor],
    nnodes: int,
    rank: int,
    live_meta: Any,
    cuda_stream: torch.cuda.Stream | None = None,
    communicator: EplbCommunicator,
) -> None:
    """Explicit upper-layer orchestration: per-layer D migrate -> E commit.

    temp_buffers are sized for one layer and intentionally reused.  Do not
    migrate the whole chunk before committing, or earlier layers would read the
    last migrated layer's staged data.
    """
    for layer_id in layer_ids:
        plans = migrate_experts_chunk(
            layer_ids=[layer_id],
            old_meta=old_meta,
            new_meta=new_meta,
            expert_weights_of_layer=expert_weights_of_layer,
            temp_buffers=temp_buffers,
            nnodes=nnodes,
            rank=rank,
            cuda_stream=cuda_stream,
            communicator=communicator,
        )
        commit_experts_chunk(
            layer_ids=[layer_id],
            plans=plans,
            temp_buffers=temp_buffers,
            expert_weights_of_layer=expert_weights_of_layer,
            live_meta=live_meta,
            new_meta=new_meta,
            cuda_stream=cuda_stream,
        )


class ExpertLoadMonitor:
    def __init__(self, *, enabled: bool, window_size: int):
        self.enabled = enabled
        self.window_size = max(1, int(window_size))
        self._slot = 0
        self._filled = 0
        self._num_layers = 0
        self._num_physical = 0
        self._device: torch.device | None = None
        self.stats: ExpertLoadStats | None = None
        self._cur_pass_count: torch.Tensor | None = None
        self._expert_load_window: torch.Tensor | None = None
        self._logged_first_record: bool = False
        self._logged_logical_without_metadata: bool = False
        # Host state gates EPLB alone. The shared device flag also lets a
        # profiler window read a pass after the placement has frozen.
        self._recording: bool = True
        self._record_on: torch.Tensor | None = None
        self._load_group: Any | None = None
        self._load_cpu_group: Any | None = None
        # ATOM_EPLB_DECODE_STATS: commit every real pass that ran tokens,
        # decode included, not only pure-prefill ones.
        self.count_all_steps: bool = bool(envs.ATOM_EPLB_DECODE_STATS)
        # Called with each real pass's counts (a placement policy's own
        # statistics, `set_pass_observer`).
        self._pass_observer = None
        # The live placement this window's slots are of
        # (`initialize_for_metadata`); None: the target's live one.
        self._meta: ExpertLocationMetadata | None = None

    def set_load_group(self, group: Any, *, cpu_group: Any | None = None) -> None:
        self._load_group = group
        self._load_cpu_group = cpu_group

    def set_pass_observer(self, observer) -> None:
        """``observer(counts, prefill_tokens=, decode_tokens=)`` sees each
        non-dummy pass's [layers, physical] counts and the pass's scheduled
        prefill and decode tokens; None removes it."""
        self._pass_observer = observer

    def initialize(
        self, *, num_layers: int, num_physical: int, device: torch.device
    ) -> None:
        """Allocate fixed-address load tensors once during EPLB runtime init."""
        if not self.enabled:
            return
        num_layers = int(num_layers)
        num_physical = int(num_physical)
        device = torch.device(device)
        if num_layers <= 0 or num_physical <= 0:
            raise ValueError(
                "ExpertLoadMonitor requires positive dimensions: "
                f"num_layers={num_layers}, num_physical={num_physical}"
            )
        if self._cur_pass_count is not None or self._expert_load_window is not None:
            if (
                self._cur_pass_count is not None
                and self._expert_load_window is not None
                and self._num_layers == num_layers
                and self._num_physical == num_physical
                and self._device == device
            ):
                return
            raise RuntimeError(
                "ExpertLoadMonitor is already initialized; runtime resizing is "
                "not allowed because CUDA graphs may capture these tensor "
                "addresses. Existing capacity/device="
                f"({self._num_layers}, {self._num_physical}, {self._device}), "
                f"requested=({num_layers}, {num_physical}, {device})."
            )

        self.stats = ExpertLoadStats(
            num_layers, num_physical, device, eplb_recording=self._recording
        )
        self._cur_pass_count = self.stats.counts
        self._record_on = self.stats.record_on
        self._expert_load_window = torch.zeros(
            (self.window_size, num_layers, num_physical),
            dtype=torch.int32,
            device=device,
        )
        self._num_layers = num_layers
        self._num_physical = num_physical
        self._device = device

    def initialize_for_metadata(self, meta: ExpertLocationMetadata) -> None:
        """Preallocate fixed-address load tensors for all EPLB layers of the
        placement ``meta``, which the window's slots are of."""
        self._meta = meta
        self.initialize(
            num_layers=meta.num_layers,
            num_physical=meta.num_physical_experts,
            device=meta.expert_map.device,
        )

    def ensure_capacity_for_metadata(self, meta: ExpertLocationMetadata) -> None:
        """Compatibility wrapper for the old lazy-capacity API."""
        self.initialize_for_metadata(meta)

    def _validate_record_shape(
        self, *, layer_id: int, num_physical: int, device: torch.device
    ) -> None:
        assert (
            self._cur_pass_count is not None and self._expert_load_window is not None
        ), (
            "ExpertLoadMonitor.record() called before initialization; "
            "initialize the EPLB runtime before warmup/cudagraph capture."
        )
        assert (
            self._device == device
        ), f"ExpertLoadMonitor.record() device mismatch: initialized on {self._device}, got {device}."
        assert layer_id < self._num_layers and num_physical == self._num_physical, (
            f"ExpertLoadMonitor.record() is outside initialized capacity: "
            f"layer_id={layer_id}, num_physical={num_physical}; "
            f"capacity=({self._num_layers}, {self._num_physical})."
        )

    @property
    def recording(self) -> bool:
        return self._recording

    def set_recording(self, on: bool) -> None:
        """Stop EPLB's record and commits on freeze; resume them on reset."""
        on = bool(on)
        if on == self._recording:
            return
        self._recording = on
        if self.stats is not None:
            self.stats.set_eplb_recording(on)
        if on and self._cur_pass_count is not None:
            # Off, no pass zeroed it: start the next pass from zero.
            self._cur_pass_count.zero_()

    def record_flag(self) -> torch.Tensor | None:
        """The device flag ([1] int32, fixed address) the route kernels read
        before they record, or None before initialization."""
        return self._record_on

    def on_forward_start(self) -> None:
        if not self.enabled or self._cur_pass_count is None or not self._recording:
            return
        self._cur_pass_count.zero_()

    def reset(self) -> None:
        """Forget the load seen so far (in place: graphs hold the addresses)."""
        self._slot = self._filled = 0
        if self._cur_pass_count is not None:
            self._cur_pass_count.zero_()
            self._expert_load_window.zero_()

    def pass_count_buffer(
        self, layer_id: int, num_physical: int
    ) -> torch.Tensor | None:
        """Return the [num_physical] cur-pass load row for layer_id, or None
        if EPLB is disabled (`enabled`) / uninitialized / out of capacity.
        Returned whatever `set_recording` says: the route kernels read the
        device flag (`record_flag`) before they add to it. Lets the fused EPLB
        map+record kernel atomic_add straight into the live buffer (same target
        as record())."""
        if not self.enabled or self._cur_pass_count is None:
            return None
        if layer_id < 0 or layer_id >= self._num_layers:
            return None
        if num_physical != self._num_physical:
            return None
        return self._cur_pass_count[layer_id]

    def record(
        self, *, layer_id: int, topk_physical: torch.Tensor, num_physical: int
    ) -> None:
        if not self.enabled or layer_id < 0 or not self._recording:
            return
        self._validate_record_shape(
            layer_id=layer_id,
            num_physical=num_physical,
            device=topk_physical.device,
        )
        assert self._cur_pass_count is not None
        load = count_physical_load(topk_physical, self._num_physical)
        self._cur_pass_count[layer_id].add_(load)
        if not self._logged_first_record:
            self._logged_first_record = True
            logger.info(
                "EPLB monitor first record: layer_id=%d num_physical=%d "
                "topk_shape=%s (stats hook is live)",
                layer_id,
                self._num_physical,
                tuple(topk_physical.shape),
            )

    def on_forward_end(
        self,
        is_dummy_run: bool,
        is_pure_prefill: bool = True,
        dp_group_tokens: int = 0,
        prefill_tokens: int = 0,
        decode_tokens: int = 0,
    ) -> None:
        if self._pass_observer is not None and not is_dummy_run:
            self._pass_observer(
                self._cur_pass_count,
                prefill_tokens=prefill_tokens,
                decode_tokens=decode_tokens,
            )
        # Commit this pass's load to the sliding window ONLY on a real
        # (non-dummy) pure-prefill forward -- the window (naive / biased)
        # balances on prefill load only, so decode / DP-mixed / dummy passes
        # are dropped here. Committing is a purely local op, so gating it
        # per-rank never desyncs the (step-driven, collective) rebalance --
        # lockstep is enforced separately by on_forward_pass_end, which
        # advances on a group-uniform prefill flag.
        # With count_all_steps (ATOM_EPLB_DECODE_STATS) every real pass in
        # which the DP group ran tokens commits, decode included, on every
        # rank: an idle rank commits its zero pass, so every rank's window
        # slot moves on the same steps and the summed windows cover the same
        # steps.
        if (
            not self.enabled
            or is_dummy_run
            or not self._recording
            or self._cur_pass_count is None
            or self._expert_load_window is None
        ):
            return
        commit = dp_group_tokens > 0 if self.count_all_steps else is_pure_prefill
        if not commit:
            return
        self._expert_load_window[self._slot].copy_(self._cur_pass_count)
        self._slot = (self._slot + 1) % self.window_size
        self._filled = min(self._filled + 1, self.window_size)

    def dump_global_physical_load(self) -> torch.Tensor | None:
        if self._expert_load_window is None or self._cur_pass_count is None:
            return None
        if self._filled == 0:
            local = torch.zeros_like(self._cur_pass_count)
        else:
            local = self._expert_load_window[: self._filled].sum(dim=0)
        return self.all_reduce_counts(local).to(torch.int32)

    def all_reduce_counts(self, local: torch.Tensor) -> torch.Tensor:
        """``local`` integer counts summed over the load group, as int64."""
        group = self._load_group if self._load_group is not None else get_tp_group()
        world_size = int(getattr(group, "world_size", 1))
        if world_size > 1:
            # Reduce the integer token counts with a standard integer all-reduce.
            # Integer SUM is exactly associative/commutative, so the reduced
            # tensor is bit-identical on every rank regardless of the reduction
            # order -- which is what lets each rank derive the SAME rebalance
            # plan locally without broadcasting it (see SGLang, which reduces the
            # load as int32 for the same reason). The previous path routed the
            # counts through aiter's float custom all-reduce + round, which relied
            # on FP determinism to stay bit-identical across ranks.
            if self._load_cpu_group is not None:
                # The communicator's Gloo group (`load_cpu_group`, the MoRI
                # ones'): the small [layers, physical] int64 table reduces
                # there, so EPLB adds no RCCL collective and no lazy
                # ncclCommInitRank stall on the first rebalance gate.
                global_load_cpu = local.to(device="cpu", dtype=torch.int64)
                torch.distributed.all_reduce(
                    global_load_cpu,
                    op=torch.distributed.ReduceOp.SUM,
                    group=self._load_cpu_group,
                )
                return global_load_cpu.to(device=local.device)
            device_group = getattr(group, "device_group", None)
            if device_group is not None:
                global_load = local.to(torch.int64)
                torch.distributed.all_reduce(
                    global_load,
                    op=torch.distributed.ReduceOp.SUM,
                    group=device_group,
                )
                return global_load
            # Fallback: no torch process group exposed -- keep the float path.
            global_load = group.all_reduce(local.to(torch.float32), ca_fp8_quant=False)
            return global_load.round().to(torch.int64)
        return local.to(torch.int64)

    def dump_global_logical_load(self) -> torch.Tensor | None:
        """Fold the observed physical load into per-logical-expert load.

        The window's load for the gated policies (``RebalancePolicy.plan``)
        and external observers; the fold itself is
        ``physical_load_to_logical_load``, which the swap policy also uses.
        Returns ``None`` when no load has been recorded
        yet. Before runtime metadata exists it returns the raw physical load as
        a compatibility fallback (shape ``[layers, physical]``) with a one-time
        warning. The physical/live-placement shapes are fixed at startup and can
        only agree, so a mismatch is asserted (not pad/truncated) to surface any
        future divergence instead of silently corrupting the statistics.
        """
        physical = self.dump_global_physical_load()
        if physical is None:
            return None
        meta = self._meta
        if meta is None:
            meta = get_live_expert_location_metadata()
        if meta is None:
            if not self._logged_logical_without_metadata and self._num_physical > 0:
                self._logged_logical_without_metadata = True
                logger.warning(
                    "EPLB logical load requested before runtime metadata is "
                    "available; returning physical load as a compatibility fallback"
                )
            return physical
        assert tuple(physical.shape) == tuple(meta.physical_to_logical_map.shape), (
            f"EPLB physical_load shape {tuple(physical.shape)} != live placement "
            f"shape {tuple(meta.physical_to_logical_map.shape)}"
        )
        return physical_load_to_logical_load(
            physical,
            meta.physical_to_logical_map,
            meta.num_logical_experts,
        )


_MONITOR: ExpertLoadMonitor | None = None
_MANAGER: EPLBManager | None = None
# The placement EPLB places each MoE layer by, keyed by the module itself
# (an nn.Module hashes by identity): the target's placed layers and, with
# ``include_draft_layers``, the drafter's. Bound once the runtime is
# initialized (`_bind_placed_layers`); empty without EPLB, where a route
# returns at once. Not keyed by `id(layer)`: `id()` raises an audit event,
# which costs ~150 ns per call once torch._inductor has added its audit hook.
_PLACED_LAYERS: dict[Any, ExpertPlacement] = {}


def _bind_placed_layers(placements: list[ExpertPlacement]) -> None:
    """Route each placed layer by its placement (`_PLACED_LAYERS`)."""
    global _PLACED_LAYERS
    _PLACED_LAYERS = {layer: p for p in placements for layer in p.layers.values()}


def get_expert_load_monitor(*, enabled: bool, window_size: int) -> ExpertLoadMonitor:
    global _MONITOR
    if (
        _MONITOR is None
        or _MONITOR.enabled != enabled
        or _MONITOR.window_size != max(1, int(window_size))
    ):
        _MONITOR = ExpertLoadMonitor(enabled=enabled, window_size=window_size)
    return _MONITOR


def get_live_expert_location_metadata() -> ExpertLocationMetadata | None:
    return _MANAGER.live_metadata if _MANAGER is not None else None


def add_eplb_commit_listener(listener: Callable[[int], None]) -> None:
    """``EPLBManager.add_commit_listener`` on the live manager."""
    _MANAGER.add_commit_listener(listener)


def _replica_spread(gathered: bool = False) -> tuple[int, int]:
    """`(dp_size, dp_rank)` the forced-remote spread mixes into a row's hash
    (see `EPLBManager.replica_spread`). `gathered` rows are the DP group's,
    held alike by every rank: hashed by the row alone, every rank picks the
    same replica for one."""
    if gathered or _MANAGER is None:
        return 1, 0
    return _MANAGER.replica_spread


def _eplb_layer_end(model: Any) -> int | None:
    """The first layer EPLB leaves alone where the model declares one
    (`eplb_layer_end`), else None: every EP MoE layer is placed."""
    end = getattr(model, "eplb_layer_end", None)
    return None if end is None else int(end)


def collect_ep_moe_layers(model: Any, all_layers: bool = False) -> dict[int, Any]:
    """Map checkpoint layer id -> EP MoE module that owns expert weights, for
    the layers before the model's `eplb_layer_end` (every layer with
    ``all_layers``: the swap policy places on decode load too). A layer past
    the placed ones is never placed (`_PLACED_LAYERS`): no remap, record or
    migration."""
    end = None if all_layers else _eplb_layer_end(model)
    layers: dict[int, Any] = {}
    for module in model.modules():
        layer_id = getattr(module, "layer_id", None)
        if isinstance(layer_id, bool) or not isinstance(layer_id, int):
            continue
        if end is not None and layer_id >= end:
            continue
        if not bool(getattr(module, "use_ep", False)):
            continue
        if not all(hasattr(module, name) for name in ("w13_weight", "w2_weight")):
            continue
        if layers.get(layer_id, module) is not module:
            raise RuntimeError(
                f"EPLB found two EP MoE layers with layer_id={layer_id}; "
                "layer_id must be the checkpoint layer index"
            )
        layers[layer_id] = module
    return layers


class ExpertPlacement:
    """MoE layers EPLB places together, on one expert layout: their live
    placement (`ExpertLocationMetadata`), load window (`ExpertLoadMonitor`),
    expert weight views, placement policy, rebalance count and why they
    stopped. `EPLBManager` holds one for the target model's placed layers
    (`EPLBManager.target`) and, with ``include_draft_layers``, one for the
    drafter's, and drives each the same way; a route finds its layer's by
    module identity (`_PLACED_LAYERS`)."""

    def __init__(self, monitor: ExpertLoadMonitor, policy: PlacementPolicy, label=""):
        # What the logs call these layers: "" (the target's) or "draft ".
        self.label = label
        self.monitor = monitor
        self.policy = policy
        self.layers: dict[int, Any] = {}
        self.meta: ExpertLocationMetadata | None = None
        # `ExpertLocationMetadata.from_trivial`'s arguments for the placement
        # a checkpoint load leaves the experts in (`initial_metadata`).
        self.initial: dict = {}
        self.weights: dict[int, ExpertSlots] = {}
        # One layer's temp buffers, reused by every layer and rebalance.
        self.temp: list[torch.Tensor] | None = None
        # 1 slot for sync; 2-slot ping-pong ring buffer for async mode.
        self.temp_slots: list[list[torch.Tensor]] = []
        # The migration transport (`create_eplb_communicator`), sized to one
        # of these layers.
        self.communicator: EplbCommunicator | None = None
        self.expert_map_tails: dict[int, torch.Tensor] = {}
        self.rebalance_count = 0
        self.last_balancedness: float | None = None
        # Why these layers rebalance no more (their policy stopped, or the
        # schedule did); None: they go on.
        self.stop_reason: str | None = None

    def initial_metadata(self) -> ExpertLocationMetadata:
        """The placement a checkpoint load leaves the experts in."""
        return ExpertLocationMetadata.from_trivial(**self.initial)

    def done(self, max_rebalances: int) -> bool:
        """These layers rebalance no more: stopped, or placed
        ATOM_EPLB_MAX_REBALANCES times (``max_rebalances`` > 0)."""
        return (
            self.stop_reason is not None or 0 < max_rebalances <= self.rebalance_count
        )


# An arm threshold that is off: never reached.
_NEVER_ARMS = 1 << 62


def _p2l_snapshot(meta: Any) -> SimpleNamespace:
    """``meta``'s physical-to-logical map copied to the CPU, with the logical
    expert count: what `migrate_experts_chunk` reads of a placement."""
    return SimpleNamespace(
        physical_to_logical_map=meta.physical_to_logical_map.detach().cpu().clone(),
        num_logical_experts=int(meta.num_logical_experts),
    )


class _AsyncMigration:
    """``use_async``: an `EPLBManager`'s background worker (`AsyncEplbWorker`)
    and the one rebalance it runs -- its placement, the layers the move
    listeners were told about, its timing. The worker transfers a layer at a
    time into a receive slot; the main thread commits each at a forward's end,
    the same layer on every EP rank (votes over ``main_cpu_group``)."""

    def __init__(
        self, manager: EPLBManager, worker: AsyncEplbWorker, main_cpu_group: Any
    ) -> None:
        self.manager = manager
        self.worker = worker
        self.main_cpu_group = main_cpu_group
        self.placement: ExpertPlacement | None = None
        # The layers the move listeners' ``before`` was called with and
        # ``after`` not yet; None: none.
        self.announced: list[int] | None = None
        self.stats: dict[str, Any] | None = None

    @property
    def in_flight(self) -> bool:
        return self.worker.in_progress or self.worker.error is not None

    def submit(
        self,
        p: ExpertPlacement,
        new_meta: ExpertLocationMetadata,
        layer_ids: list[int],
        *,
        rearrange_ms: float,
    ) -> None:
        """Start moving ``layer_ids`` of ``p`` to ``new_meta`` in the background."""
        assert p.meta is not None
        # Slot ownership is checked once a rebalance: each layer's commit skips
        # it (check_expert_map=False), a D2H torch.equal sync a layer otherwise.
        p.meta.assert_expert_map_unchanged(new_meta, layer_ids)
        logger.info(
            "EPLB %sasync rebalance #%d ep_rank=%d: rearrange=%.1fms; "
            "submitting %d layers to the background worker",
            p.label,
            p.rebalance_count,
            p.meta.ep_rank,
            rearrange_ms,
            len(layer_ids),
        )
        listeners = self.manager._move_listeners
        if listeners:
            layers = {i: p.layers[i] for i in layer_ids}
            for before, _ in listeners:
                before(layers)
        self.placement = p
        self.announced = list(layer_ids)
        try:
            # The old and new maps on the CPU, taken once here: the main
            # thread's commits of earlier layers cannot change the old map
            # under the worker's plan of later ones, and the worker never
            # `.tolist()`s a device tensor (a D2H sync on the main stream).
            new_snapshot = _p2l_snapshot(new_meta)
            self.stats = {
                "rebalance_id": p.rebalance_count,
                "t_start": time.perf_counter(),
                "transfer_ms": [],
                "commit_ms": [],
                "moved_slots": 0,
            }
            self.worker.submit(
                layer_ids=list(layer_ids),
                old_meta=_p2l_snapshot(p.meta),
                new_meta=new_meta,
                transfer_fn=partial(self._transfer, p, new_snapshot, self.stats),
                communicator=p.communicator,
            )
        except BaseException:
            self._finish_announcement()
            raise

    def poll(self) -> bool:
        """Commit the layer every rank has ready, if any. True while the
        rebalance is still in flight."""
        if not self.in_flight:
            return False
        try:
            self.worker.try_consume_ready(self.main_cpu_group, self._commit)
        except BaseException:
            self._finish_announcement()
            raise
        return self.worker.in_progress

    def finish(self) -> None:
        """Commit every remaining layer of the rebalance in flight, blocking."""
        if not self.in_flight:
            return
        try:
            self.worker.drain(self.main_cpu_group, self._commit)
        except BaseException:
            self._finish_announcement()
            raise

    def discard(self) -> None:
        """Cancel the rebalance in flight at its next layer, in lockstep; the
        layers it had not committed stay where they are. Then line the ranks
        up on the main group: the main-thread migration that follows (reset,
        restore) fences on the worker's group, whose timeout is short."""
        if self.in_flight:
            try:
                self.worker.drain(self.main_cpu_group, commit_fn=None, cancel=True)
            finally:
                self._finish_announcement()
        self.manager.target.communicator.barrier()

    def close(self, *, timeout: float | None) -> None:
        """Stop the worker (`AsyncEplbWorker.close`); re-raises its
        ``TimeoutError`` while its thread is still alive. A move listener
        failing on the closing ``after()`` is logged: teardown goes on."""
        try:
            self.worker.close(timeout=timeout)
        except BaseException:
            if self.worker.is_alive:
                raise
            logger.exception("AsyncEplbWorker.close() raised after thread exit")
        try:
            self._finish_announcement()
        except Exception:
            logger.exception("EPLB: a move listener failed at close")

    def _finish_announcement(self) -> None:
        """Tell the move listeners ``after(layers, current_rows, False)`` once
        for the layers announced (completion, discard, error, close)."""
        layer_ids, p = self.announced, self.placement
        self.announced = self.placement = self.stats = None
        listeners = self.manager._move_listeners
        if layer_ids is None or not listeners:
            return
        layers = {i: p.layers[i] for i in layer_ids}
        p2l = p.meta.physical_to_logical_map
        rows = {i: p2l[i].tolist() for i in layers}
        for _, after in listeners:
            after(layers, rows, False)

    def _transfer(
        self,
        p: ExpertPlacement,
        new_snapshot: SimpleNamespace,
        stats: dict[str, Any],
        layer_id: int,
        old_meta: SimpleNamespace,
        _new_meta: Any,
        bg_stream: torch.cuda.Stream | None,
    ) -> BufferCopyPlan:
        """The worker's transfer of one layer into the communicator's active
        receive slot (on the worker thread)."""
        t0 = time.perf_counter()
        plans = migrate_experts_chunk(
            layer_ids=[layer_id],
            old_meta=old_meta,
            new_meta=new_snapshot,
            expert_weights_of_layer=p.weights,
            temp_buffers=p.temp_slots[p.communicator.active_buffer_slot],
            nnodes=self.manager._nnodes,
            rank=self.manager._ep_rank,
            cuda_stream=bg_stream,
            communicator=p.communicator,
        )
        stats["transfer_ms"].append((time.perf_counter() - t0) * 1e3)
        return plans[layer_id]

    def _commit(self, pending: PendingLayerCommit) -> None:
        """The main thread's commit of one transferred layer, in lockstep."""
        p = self.placement
        assert p is not None and p.meta is not None
        layer_id = pending.layer_id
        t0 = time.perf_counter()
        p.policy.before_layers_commit([layer_id])
        commit_layer(
            plan=pending.copy_plan,
            temp_buffers=p.temp_slots[pending.buffer_slot],
            expert_weights=p.weights[layer_id],
            live_meta=p.meta,
            new_meta=pending.new_meta,
            layer_id=layer_id,
            cuda_stream=None,
            check_expert_map=False,
        )
        commit_ms = (time.perf_counter() - t0) * 1e3
        self.manager._committed(layer_id)
        stats = self.stats
        assert stats is not None
        stats["commit_ms"].append(commit_ms)
        stats["moved_slots"] += len(pending.copy_plan)
        if not pending.is_last:
            return
        t_list, c_list = stats["transfer_ms"], stats["commit_ms"]
        logger.info(
            "EPLB %sasync rebalance #%d ep_rank=%d DONE: committed %d layers "
            "(moved_slots=%d, bg_transfer_avg=%.2fms, bg_transfer_max=%.2fms, "
            "main_commit_avg=%.2fms, main_commit_max=%.2fms, wall=%.1fms)",
            p.label,
            stats["rebalance_id"],
            p.meta.ep_rank,
            len(c_list),
            stats["moved_slots"],
            sum(t_list) / max(len(t_list), 1),
            max(t_list, default=0.0),
            sum(c_list) / len(c_list),
            max(c_list),
            (time.perf_counter() - stats["t_start"]) * 1e3,
        )
        self._finish_announcement()


class EPLBManager:
    """Module-B scheduler/trigger manager.

    Scope for now:
    - periodic step progression on every forward (including dummy)
    - balancedness gate on module-A physical load
    - state-machine trigger for owner-provided C/D/E execution
    """

    def __init__(
        self,
        *,
        enabled: bool,
        monitor: ExpertLoadMonitor,
        rebalance_interval: int,
        rebalance_min_balancedness: float,
        rebalance_balancedness_agg: str,
        placement_policy: str = "naive",
        communicator: str = "rccl",
        use_async: bool = False,
        slot_order: str = "none",
    ):
        self.enabled = enabled
        self.rebalance_interval = int(rebalance_interval)
        self.rebalance_min_balancedness = float(rebalance_min_balancedness)
        self.rebalance_balancedness_agg = str(rebalance_balancedness_agg).lower()
        self.placement_policy = str(placement_policy).lower().strip()
        # EPLBConfig's, validated there: the migration transport's name
        # (`create_eplb_communicator`) and whether it runs in the background.
        self.communicator_name = communicator
        self.use_async = use_async
        self.slot_order = slot_order  # EPLBConfig's, normalized there
        # The target model's placed layers; with ``include_draft_layers`` the
        # drafter's are a second placement (`_draft_placement`). Every one is
        # driven the same way: arm, reset, restore, the forward hooks, the
        # start placement and the schedule.
        self.target = ExpertPlacement(
            monitor, make_placement_policy(self.placement_policy, self.slot_order)
        )
        self.placements: list[ExpertPlacement] = [self.target]
        assert self.rebalance_interval > 0, "eplb_rebalance_interval must be > 0"
        assert (
            self.rebalance_interval >= self.monitor.window_size
        ), "eplb_rebalance_interval must be >= eplb_load_window_size"
        assert self.rebalance_balancedness_agg in (
            "min",
            "mean",
        ), "eplb_rebalance_balancedness_agg must be one of {'min','mean'}"
        # 0 = rebalance for the life of the process.
        self.max_rebalances = max(0, envs.ATOM_EPLB_MAX_REBALANCES)
        # ATOM_EPLB_DECODE_STATS: the schedule advances once per forward in
        # which the DP group ran real tokens (decode included) instead of once
        # per prefill step, so a P/D decode instance, which never prefills,
        # rebalances too. The count comes from the step's DP all_gather, the
        # same on every rank, so no collective is added. ARM_TOKENS /
        # ARM_FORWARDS hold the schedule until that much real load has run
        # (the first threshold reached arms), then drop the window and start:
        # warm-up and the load ramp do not reach the learned placement.
        self.decode_stats = bool(envs.ATOM_EPLB_DECODE_STATS)
        arm_tokens = max(0, envs.ATOM_EPLB_DECODE_ARM_TOKENS)
        arm_forwards = max(0, envs.ATOM_EPLB_DECODE_ARM_FORWARDS)
        if not self.decode_stats:
            arm_tokens = arm_forwards = 0
        self.decode_arm_tokens = arm_tokens or _NEVER_ARMS
        self.decode_arm_forwards = arm_forwards or _NEVER_ARMS
        self._disarm()
        self._rebalancing_stopped = False
        self._gen = self._entrypoint()
        self._commit_listeners: list[Callable[[int], None]] = []
        self._move_listeners: list[tuple[Callable, Callable]] = []
        self._ep_group: Any | None = None
        # use_async: the background worker and the rebalance it runs
        # (`_AsyncMigration`); None: migration runs on the main thread.
        self._async: _AsyncMigration | None = None
        self._ep_rank: int = 0
        self._nnodes: int = 1
        self._rebalance_layers_per_chunk: int = 64
        self._p2p_batch_chunk_size: int = 32
        # True iff the DP group == the migration (EP) group. When True the DP
        # sync's `any_rank_has_prefill` already spans exactly the migration
        # collective, so the prefill gate reuses it for free (no extra collective).
        # When False we OR the local prefill flag over the migration group
        # ourselves. Resolved once in bind_runtime_owner (fail-safe default False
        # => self-compute, which is always correct).
        self._dp_is_migration_group: bool = False
        # (dp_size, dp_rank): the forced-remote replica spread hashes this DP
        # rank's row r as r * dp_size + dp_rank, so the ranks' rows stay apart
        # (each routes its own rows) and a DP group's TP peers, which hold the
        # same rows, agree. Resolved in bind_runtime_owner.
        self.replica_spread: tuple[int, int] = (1, 0)
        # Where the experts of some layers already are (`set_start_placement`).
        self._start_placement: dict = {}

    @property
    def monitor(self) -> ExpertLoadMonitor:
        """The target's load window."""
        return self.target.monitor

    @property
    def policy(self) -> PlacementPolicy:
        """The target's placement policy (``placement_policy``)."""
        return self.target.policy

    @property
    def live_metadata(self) -> ExpertLocationMetadata | None:
        """The target's live placement (None before the runtime is up)."""
        return self.target.meta

    @live_metadata.setter
    def live_metadata(self, meta: ExpertLocationMetadata | None) -> None:
        self.target.meta = meta

    def bind_runtime_owner(self, owner: Any) -> None:
        """Scan the owner's model for EP MoE layers and build runtime metadata.

        Idempotent: once ``live_metadata`` is built the call is a no-op, so it is
        safe to invoke once at model-runner init. Fail-loud on misconfiguration
        (missing model / EP MoE layers / EP group) — EPLB is only reached when
        explicitly enabled, so a broken wiring should crash at startup rather
        than silently no-op through the whole run.
        """
        self._maybe_initialize_runtime(owner)

    def _check_decode_stats_layers(self, layers: dict[int, Any]) -> None:
        """ATOM_EPLB_DECODE_STATS needs every rank to record its own rows only.

        Where the MoE gathers the DP group's routed rows to every rank
        (``gathers_dp_rows``: all_gather + reduce_scatter, no all-to-all
        kernel), each rank records the whole group's load instead of its own
        rows. Decode statistics are built and tested for the all-to-all
        backends only, so that path is refused at start-up; the prefill
        schedule is unaffected.

        Simulated DP (``dp_logical_size`` above the real DP size, under
        ``--fake-eplb``) on more than one real DP rank takes the gather path
        whatever ``--all2all-backend`` asks for, so it gets its own message:
        switching backend does not help there."""
        if not self.decode_stats:
            return
        gathering = sorted(
            layer_id for layer_id, layer in layers.items() if layer.gathers_dp_rows
        )
        simulated = [
            layer_id
            for layer_id in gathering
            if layers[layer_id].moe_parallel_config.dp_logical_ratio > 1
        ]
        if simulated:
            raise RuntimeError(
                "ATOM_EPLB_DECODE_STATS=1 is not supported under simulated DP "
                "(dp_logical_size above the real DP size, --fake-eplb on fewer "
                f"devices; {len(simulated)} EPLB layer(s), first {simulated[0]}). "
                "With more than one real DP rank, simulated DP gathers the DP "
                "group's routed rows to every rank (all_gather/reduce_scatter) "
                "whatever --all2all-backend requests, so no all-to-all backend "
                "is available: every rank would record the whole group's expert "
                "load instead of its own rows. Unset ATOM_EPLB_DECODE_STATS, or "
                "launch the full DP size."
            )
        if gathering:
            raise RuntimeError(
                "ATOM_EPLB_DECODE_STATS=1 is not supported when the MoE gathers "
                "the DP group's routed rows to every rank (all_gather/"
                "reduce_scatter with no all-to-all kernel: --all2all-backend "
                "none, or auto with MoRI unavailable or ATOM_DISABLE_MORI_EP=1; "
                f"{len(gathering)} EPLB layer(s), first {gathering[0]}). Every "
                "rank would record the whole group's expert load instead of its "
                "own rows. Use an all-to-all backend, where each rank "
                "records only its own rows: MoRI (--all2all-backend "
                "high-throughput / low-latency, or the default with MoRI "
                "available) or --all2all-backend rccl; or unset "
                "ATOM_EPLB_DECODE_STATS."
            )

    def _check_decode_stats_group(self, ep_size: int) -> None:
        """ATOM_EPLB_DECODE_STATS advances the schedule on the step's DP
        all_gather, which spans the migration group only when the DP group is
        that group (DP attention + EP over the same ranks). Refused at EPLB
        init otherwise, naming the layout."""
        if not self.decode_stats or self._dp_is_migration_group:
            return
        dp_size = self.replica_spread[0]
        tp_size = get_tp_group().world_size
        if not get_current_atom_config().enable_dp_attention:
            layout = "no DP attention: EP spans the TP group, not a DP group"
        elif dp_size == 1:
            layout = (
                "one real DP rank (simulated DP, dp_logical_size above the real "
                "DP size, on a single real DP rank): the DP all_gather spans "
                "that rank only"
            )
        elif tp_size > 1:
            layout = f"TP={tp_size} inside each DP rank: EP spans DP x TP ranks"
        else:
            layout = "the DP group's ranks differ from the EP group's"
        raise RuntimeError(
            "ATOM_EPLB_DECODE_STATS=1 needs the DP group to be the EPLB "
            "migration (EP) group, whose DP all_gather the decode schedule "
            f"counts tokens from: DP size {dp_size}, EP size {ep_size}, "
            f"{layout}. Launch DP attention with TP=1 per DP rank and EP over "
            "the same ranks (--enable-dp-attention), or unset "
            "ATOM_EPLB_DECODE_STATS."
        )

    def _place(self, p: ExpertPlacement, layers: dict[int, Any]) -> None:
        """Build ``p``'s runtime state over ``layers`` (fail-loud): one MoE
        layout across them, each with a MoE method that places experts; its
        live placement starts where a checkpoint load leaves the experts."""
        first_layer = layers[min(layers)]
        num_physical = int(getattr(first_layer, "global_num_experts", 0))
        num_redundant = int(getattr(first_layer, "num_redundant_experts", 0))
        assert num_physical > num_redundant
        num_logical = num_physical - num_redundant
        ep_size = int(first_layer.ep_size)
        ep_rank = int(first_layer.ep_rank)
        if num_physical % ep_size != 0:
            raise RuntimeError(
                "EPLB physical experts must be divisible by ep_size: "
                f"num_physical={num_physical}, ep_size={ep_size}"
            )
        for layer_id, layer in layers.items():
            layer_physical = int(getattr(layer, "global_num_experts", 0))
            layer_redundant = int(getattr(layer, "num_redundant_experts", 0))
            assert layer_physical > layer_redundant
            layer_logical = layer_physical - layer_redundant
            layer_ep_size = int(layer.ep_size)
            if (
                layer_logical != num_logical
                or layer_physical != num_physical
                or layer_ep_size != ep_size
            ):
                raise RuntimeError(
                    "EPLB requires a uniform MoE layout across managed layers: "
                    f"layer_id={layer_id}, logical={layer_logical}, "
                    f"physical={layer_physical}, ep_size={layer_ep_size}; "
                    f"expected logical={num_logical}, physical={num_physical}, "
                    f"ep_size={ep_size}"
                )
        # Only a method that places experts (`places_experts`) remaps the
        # routes to the placement and records their load: on another the
        # layer's load window stays empty and no rebalance ever counts.
        unplaced = {
            layer_id: type(layer.quant_method).__name__
            for layer_id, layer in layers.items()
            if not layer.quant_method.places_experts
        }
        if unplaced:
            raise RuntimeError(
                f"EPLB cannot place the {p.label or 'target '}MoE layers "
                f"{sorted(unplaced)}: their MoE method "
                f"({sorted(set(unplaced.values()))}) does not place experts "
                "(`places_experts`: it neither maps routes to the placement nor "
                "records their load; Mxfp4MoEMethod does). "
                + (
                    "Unset eplb include_draft_layers."
                    if p is not self.target
                    else "Turn EPLB off for this model."
                )
            )
        device = first_layer.w13_weight.device
        # Rows of leading dense layers stay zero-load and are never migrated.
        p.initial = {
            "num_layers": max(layers) + 1,
            "num_logical_experts": num_logical,
            "num_physical_experts": num_physical,
            "ep_size": ep_size,
            "ep_rank": ep_rank,
            "device": device,
        }
        p.meta = p.initial_metadata()
        p.layers = layers
        num_local = p.meta.num_local_physical_experts
        p.weights = {
            layer_id: self.expert_weight_views(layer, num_local)
            for layer_id, layer in layers.items()
        }
        # Guard the trivial placement against the checkpoint loader BEFORE
        # _bind_layer_expert_maps overwrites layer.expert_map with our copy.
        self._assert_placement_matches_loaded(p)
        self._bind_layer_expert_maps(p)

    def _draft_placement(self, owner: Any) -> ExpertPlacement | None:
        """The placement of the drafter's MoE layers where the EPLB config
        includes them (``include_draft_layers``), else None. Fail-loud: asked
        for, it needs a drafter with EP MoE layers whose ids are none of the
        target's (the move listeners and a weight cache daemon know a layer
        by its id), each without redundant slots: a draft placement is a
        permutation of its experts over the slots it was loaded into, by
        balanced packing (the naive policy, no replicas), on its own load
        window and the target's schedule."""
        if not get_current_atom_config().eplb_config.include_draft_layers:
            return None
        drafter = getattr(owner, "drafter", None)
        if drafter is None:
            raise RuntimeError(
                "eplb include_draft_layers is set but this runner has no "
                "drafter model (--method dspark / mtp)"
            )
        layers = collect_ep_moe_layers(drafter.model, all_layers=True)
        if not layers:
            raise RuntimeError(
                "eplb include_draft_layers is set but the drafter has no EP "
                "MoE layers with expert weights"
            )
        for layer_id, layer in layers.items():
            redundant = int(layer.num_redundant_experts)
            # `shared_is_routed` itself, not only num_logical != physical: a
            # routed shared expert pads no slot where the experts already
            # divide by ep_size (128 routed + 2 shared on EP2).
            if (
                redundant
                or layer.expert_layout.shared_is_routed
                or int(layer.expert_layout.num_logical) != int(layer.global_num_experts)
            ):
                raise RuntimeError(
                    "eplb include_draft_layers places a draft MoE layer as a "
                    "permutation of its experts over its slots, but draft "
                    f"layer {layer_id} has {redundant} redundant slot(s) / "
                    "a shared expert routed among them (a fused shared "
                    "expert builds the draft under EPLB's layout, "
                    "`draft_eplb_slots`): unset include_draft_layers or the "
                    "shared-expert fusion"
                )
        shared = sorted(set(layers) & set(self.target.layers))
        if shared:
            raise RuntimeError(
                "eplb include_draft_layers needs draft MoE layer ids apart from "
                f"the target's EPLB layers; both have {shared}"
            )
        self._check_decode_stats_layers(layers)
        monitor = ExpertLoadMonitor(enabled=True, window_size=self.monitor.window_size)
        monitor.count_all_steps = self.monitor.count_all_steps
        # No replicas in a draft layer: `naive`'s order is already the one
        # ``slot_order`` "remote_first" would give.
        draft = ExpertPlacement(monitor, RebalancePolicy(_placement_naive), "draft ")
        self._place(draft, layers)
        m = draft.meta
        logger.info(
            "EPLB draft layers placed too: layers=%s num_experts=%d ep_size=%d",
            sorted(layers),
            m.num_physical_experts,
            m.ep_size,
        )
        return draft

    def _maybe_initialize_runtime(self, owner: Any) -> None:
        if self.live_metadata is not None:
            return
        model = getattr(owner, "model", None)
        if model is None or not hasattr(model, "modules"):
            raise RuntimeError(
                "EPLB is enabled but the runtime owner has no model.modules(); "
                "cannot initialize manager-owned ExpertLocationMetadata"
            )

        layers = collect_ep_moe_layers(model, all_layers=self.policy.places_all_layers)
        if not layers:
            raise RuntimeError(
                "EPLB is enabled but no EP MoE layers with expert weights "
                "were found; check enable_expert_parallel and model wiring"
            )
        self._check_decode_stats_layers(layers)
        if self.slot_order != "none":
            # The order serves a kernel that reads a GPU's slot order
            # (`reads_slot_order`: MegaMoE); refused on any other method.
            others = {
                layer_id: type(layer.quant_method).__name__
                for layer_id, layer in layers.items()
                if not layer.quant_method.reads_slot_order
            }
            if others:
                raise RuntimeError(
                    f"eplb slot_order {self.slot_order!r} orders the slots for "
                    "a MoE kernel that reads them (MegaMoE); the MoE layers "
                    f"{sorted(others)} run {sorted(set(others.values()))}, "
                    "which does not. Set slot_order to 'none'."
                )
        self._place(self.target, layers)

        try:
            from aiter.dist.parallel_state import get_ep_group

            ep = get_ep_group()
            self._ep_group = ep.device_group
            self._ep_rank = int(ep.rank_in_group)
            ep_global_ranks = torch.distributed.get_process_group_ranks(self._ep_group)
            # If the DP group is exactly the migration group, the DP sync's
            # any_rank_has_prefill already spans it -> reuse it (free). Otherwise
            # keep False and OR the prefill flag over the migration group ourselves.
            try:
                from aiter.dist.parallel_state import get_dp_group

                dp = get_dp_group()
                self.replica_spread = (int(dp.world_size), int(dp.rank_in_group))
                dp_ranks = torch.distributed.get_process_group_ranks(dp.device_group)
                self._dp_is_migration_group = sorted(dp_ranks) == sorted(
                    ep_global_ranks
                )
            except Exception:  # noqa: BLE001 - defensive DP-group detection
                self._dp_is_migration_group = False
            logger.info("EPLB dp_is_migration_group=%s", self._dp_is_migration_group)
        except Exception as exc:
            raise RuntimeError(
                "EPLB is enabled but EP process group is unavailable; "
                "manager-owned runtime metadata cannot safely rebalance"
            ) from exc

        self._check_decode_stats_group(len(ep_global_ranks))

        draft = self._draft_placement(owner)
        if draft is not None:
            self.placements.append(draft)

        for p in self.placements:
            assert p.meta is not None
            self._check_policy_deployment(
                p.meta.num_logical_experts,
                p.meta.num_physical_experts,
                p.meta.ep_size,
                placement=p,
            )

        try:
            cfg = get_current_atom_config().eplb_config
            self._rebalance_layers_per_chunk = int(
                getattr(cfg, "rebalance_layers_per_chunk", 64)
            )
            self._p2p_batch_chunk_size = int(getattr(cfg, "p2p_batch_chunk_size", 32))
        except Exception:  # noqa: BLE001 - optional eplb_config, fall back to defaults
            self._rebalance_layers_per_chunk = 64
            self._p2p_batch_chunk_size = 32

        groups = create_eplb_groups(
            self.communicator_name, ep_global_ranks, use_async=self.use_async
        )
        # Pre-allocate ONE layer's temp buffers a placement reuses across every
        # layer and every rebalance (async: 2 slots, the background transfer of
        # layer i+1 overlapping the main thread's commit of layer i), or adopt
        # the ones the communicator owns. Allocating per-layer per-rebalance
        # under a loaded server (KV budget full) spikes memory and OOMs.
        # Reserved here -- before KV-cache sizing (model_runner initializes EPLB
        # first) -- so the KV budget accounts for it. All DSv4 MoE layers share
        # expert shape.
        num_buffers = 2 if self.use_async else 1
        try:
            for p in self.placements:
                assert p.meta is not None
                p.communicator = create_eplb_communicator(
                    backend=self.communicator_name,
                    groups=groups,
                    rank=self._ep_rank,
                    world_size=p.meta.ep_size,
                    expert_weights_of_layer=p.weights,
                    num_buffers=num_buffers,
                    p2p_batch_chunk_size=self._p2p_batch_chunk_size,
                )
                p.temp_slots = p.communicator.owned_expert_buffers or [
                    [torch.empty_like(w) for w in p.weights[min(p.layers)]]
                    for _ in range(num_buffers)
                ]
                p.temp = p.temp_slots[0]
                staging = bind_staging(p.weights)
                if staging is not None:
                    logger.info(
                        "EPLB: %.2f GiB of send buffers for %sstaged layers",
                        sum(t.nbytes for t in staging) / (1 << 30),
                        p.label,
                    )
                p.monitor.set_load_group(ep, cpu_group=p.communicator.load_cpu_group)
        except BaseException:
            self.close()
            raise

        m = self.live_metadata
        assert m is not None
        logger.info(
            "EPLB runtime initialized: layers=%d (%d..%d) num_logical=%d "
            "num_physical=%d ep_size=%d ep_rank=%d communicator=%s use_async=%s",
            len(layers),
            min(layers),
            max(layers),
            m.num_logical_experts,
            m.num_physical_experts,
            m.ep_size,
            m.ep_rank,
            self.communicator_name,
            self.use_async,
        )
        try:
            for p in self.placements:
                assert p.meta is not None
                p.monitor.initialize_for_metadata(p.meta)
                p.policy.start(p.monitor, p.meta)
            # Initialize redundant physical slots the checkpoint loader left empty.
            # At init the weights are loaded, the EP group is up, and no forward has
            # run yet -- an idle window for the trivial copy.
            for p in self.placements:
                # The layers whose experts are elsewhere already are taken as they are.
                start = self._start_placement
                kept = self._adopt(start, placement=p) if start else set()
                self.fill_redundant(
                    [i for i in sorted(p.layers) if i not in kept], placement=p
                )
            # Start the async worker AFTER synchronous startup fill_redundant finishes.
            if self.use_async:
                worker = AsyncEplbWorker(
                    device=layers[min(layers)].w13_weight.device,
                    num_buffers=num_buffers,
                    worker_cpu_group=groups.runtime,
                )
                self._async = _AsyncMigration(self, worker, groups.main)
        except BaseException:
            self.close()
            raise
        # From here on a route finds its layer's placement in one lookup.
        _bind_placed_layers(self.placements)

    def _adopt(self, rows: dict, *, placement: ExpertPlacement | None = None) -> set:
        """Start ``placement`` (the target's by default) from where the
        experts of its layers in ``rows`` already are ({layer id: physical ->
        logical}, the same on every rank). Returns those layers. At init,
        before a commit listener exists."""
        p = placement or self.target
        m = p.meta
        kept = set(rows) & set(p.layers)
        if not kept:
            return kept
        p2l = m.physical_to_logical_map.clone()
        for layer_id in kept:
            p2l[layer_id] = torch.tensor(rows[layer_id], dtype=p2l.dtype)
        rebuilt = [
            _rebuild_placement_from_p2l(row, m.num_logical_experts) for row in p2l
        ]
        phyrank, logcnt = (torch.stack(x) for x in list(zip(*rebuilt))[1:])
        if int(logcnt.min()) < 1:
            raise RuntimeError(
                "EPLB cannot start from the expert placement it was given: an "
                "expert has no slot there"
            )
        there = ExpertLocationMetadata.from_rebalance_result(
            physical_to_logical_map=p2l,
            logical_to_physical_map=_build_logical_to_physical_map(
                p2l, phyrank, logcnt
            ),
            logical_replica_count=logcnt,
            ep_size=m.ep_size,
            ep_rank=m.ep_rank,
            max_num_replicas=m.max_num_replicas,
        )
        m.update(there, sorted(kept))
        logger.info(
            "EPLB starts from the placement given: %d %slayers", len(kept), p.label
        )
        return kept

    def _move(
        self,
        layer_ids: list[int],
        old_meta,
        new_meta,
        initial=False,
        *,
        placement: ExpertPlacement | None = None,
    ) -> None:
        """Migrate and commit these layers' experts (of ``placement``, the
        target's by default), a layer at a time, its commit listeners after
        each; the move listeners before the first and after the last
        (``initial``: see `add_move_listener`)."""
        p = placement or self.target
        p.communicator.set_buffer_slot(0)
        heard = self._move_listeners
        if heard:
            layers = {i: p.layers[i] for i in layer_ids}
            for before, _ in heard:
                before(layers)
        for layer_id in layer_ids:
            migrate_and_commit_chunk(
                layer_ids=[layer_id],
                old_meta=old_meta,
                new_meta=new_meta,
                expert_weights_of_layer=p.weights,
                temp_buffers=p.temp,
                nnodes=self._nnodes,
                rank=self._ep_rank,
                live_meta=p.meta,
                cuda_stream=None,
                communicator=p.communicator,
            )
            self._committed(layer_id)
        if heard:
            p2l = p.meta.physical_to_logical_map
            rows = {i: p2l[i].tolist() for i in layer_ids}
            for _, after in heard:
                after(layers, rows, initial)

    def _committed(self, layer_id: int) -> None:
        for listener in self._commit_listeners:
            listener(layer_id)

    def _check_policy_deployment(
        self,
        num_logical: int,
        num_physical: int,
        ep_size: int,
        *,
        placement: ExpertPlacement | None = None,
    ) -> None:
        """Let the policy (``placement``'s, the target's by default) refuse
        the MoE layout or the parallel deployment at start (once the EP and
        DP groups are known)."""
        (placement or self.target).policy.check_deployment(
            num_logical=num_logical,
            num_physical=num_physical,
            ep_size=ep_size,
            dp_size=self.replica_spread[0],
        )

    @staticmethod
    def expert_weight_views(layer: Any, num_local: int) -> ExpertSlots:
        """``layer``'s live expert weights as ``ExpertSlots``: expert-major
        ``[num_local, ...]`` tensors a migration copies and writes slots of in
        place, through the slots' ``copy`` / ``write``."""
        # Specialized quant methods own their live weight layout. Ask the method
        # for expert-major views so EPLB never needs to know Mega-private fields
        # or shuffle details; a method may return ``ExpertSlots`` to own slot
        # copies/writes too. Methods without this hook use the legacy collector.
        quant_method = getattr(layer, "quant_method", None)
        provider = getattr(quant_method, "get_eplb_weight_views", None)
        if callable(provider):
            method_views = provider(layer)
            if method_views is not None:
                if not method_views:
                    raise RuntimeError(
                        "EPLB quant method returned no live expert weights"
                    )
                for tensor in method_views:
                    if tensor.dim() == 0 or int(tensor.shape[0]) != num_local:
                        raise RuntimeError(
                            "EPLB quant method must return expert-major "
                            f"weights with shape[0]={num_local}, got "
                            f"shape={tuple(tensor.shape)}."
                        )
                return _as_slots(method_views)

        return ExpertSlots(collect_expert_views(layer, num_local))

    def _bind_layer_expert_maps(self, p: ExpertPlacement) -> None:
        assert p.meta is not None
        num_physical = p.meta.num_physical_experts
        device = p.meta.expert_map.device
        for layer_id, layer in p.layers.items():
            old_map = getattr(layer, "expert_map", None)
            if isinstance(old_map, torch.Tensor) and old_map.numel() > int(
                getattr(layer, "global_num_experts", num_physical)
            ):
                tail = old_map[int(layer.global_num_experts) :].clone()
            else:
                tail = torch.empty(0, dtype=torch.int32, device=device)
            p.expert_map_tails[layer_id] = tail
            runtime_map = torch.empty(
                num_physical + int(tail.numel()), dtype=torch.int32, device=device
            )
            runtime_map[:num_physical].copy_(p.meta.expert_map[layer_id])
            if tail.numel() > 0:
                runtime_map[num_physical:].copy_(tail.to(runtime_map.device))
            layer.expert_map = runtime_map
            if getattr(layer, "expert_mask", None) is not None:
                layer.expert_mask = (runtime_map > -1).to(torch.int32)

    def _assert_placement_matches_loaded(self, p: ExpertPlacement) -> None:
        """Sanity-check the trivial placement against the checkpoint loader.

        `from_trivial` declares the initial physical->logical placement and
        derives expert_map independently; the model loader (determine_expert_map +
        weight_loader) established its own. They MUST agree, else migration and
        dispatch operate on a wrong picture. Both are layer-invariant, so checking
        one representative MoE layer suffices. Assert instead of trusting blindly:
          - base p2l is identity (loader convention: logical e -> physical slot e);
          - our expert_map equals the loader's layer.expert_map.
        """
        m = p.meta
        assert m is not None
        num_logical = m.num_logical_experts
        num_physical = m.num_physical_experts
        layer_id = min(p.layers)
        base = m.physical_to_logical_map[layer_id, :num_logical]
        expected = torch.arange(num_logical, dtype=base.dtype, device=base.device)
        assert torch.equal(base, expected), (
            "EPLB initial placement base p2l is not identity; incompatible with "
            "the checkpoint loader (logical e must load into physical slot e)"
        )
        loaded = getattr(p.layers[layer_id], "expert_map", None)
        if isinstance(loaded, torch.Tensor):
            ours = m.expert_map[layer_id].to(loaded.device)
            assert torch.equal(ours, loaded[:num_physical]), (
                "EPLB expert_map disagrees with the loader's determine_expert_map; "
                "per-rank physical->local ownership mismatch"
            )

    def _base_only_metadata(self, p: ExpertPlacement) -> ExpertLocationMetadata:
        """Copy of ``p``'s live placement with redundant slots emptied (-1).

        Used as the `old` side of fill_redundant's migration: its only diff vs
        the live (trivial) placement is the redundant slots, so migrating old->new
        copies each logical expert into its redundant replicas.
        """
        m = p.meta
        assert m is not None
        num_layers = m.num_layers
        num_logical = m.num_logical_experts
        num_physical = m.num_physical_experts
        dev = m.physical_to_logical_map.device
        ident = torch.arange(num_logical, dtype=torch.int32, device=dev)
        p2l = torch.full((num_layers, num_physical), -1, dtype=torch.int32, device=dev)
        p2l[:, :num_logical] = ident.unsqueeze(0).expand(num_layers, -1)
        logcnt = torch.ones((num_layers, num_logical), dtype=torch.int32, device=dev)
        l2p = torch.full(
            (num_layers, num_logical, 1), -1, dtype=torch.int32, device=dev
        )
        l2p[:, :, 0] = ident.unsqueeze(0).expand(num_layers, -1)
        return ExpertLocationMetadata.from_rebalance_result(
            physical_to_logical_map=p2l,
            logical_to_physical_map=l2p,
            logical_replica_count=logcnt,
            ep_size=m.ep_size,
            ep_rank=m.ep_rank,
            max_num_replicas=1,
        )

    def fill_redundant(
        self,
        layer_ids: list[int] | None = None,
        *,
        placement: ExpertPlacement | None = None,
    ) -> None:
        """Copy each logical expert of ``placement`` (the target's by
        default) into its redundant physical replica slots, at init and again
        once a load has rewritten the experts (``layer_ids``: of those layers,
        which are at the trivial placement; None: of every one).

        The checkpoint loader only fills base slots (physical id < num_logical);
        the redundant slots declared by `from_trivial` are uninitialized after
        a load from disk, and hold the earlier placement's experts after one
        written in place, so dispatch to them before the first rebalance would
        read garbage.
        This makes the loaded weights match the trivial placement by reusing the
        migrate+commit path (old = base-only, new = live) -- a plain P2P copy from
        the base holders. No-op when there are no redundant experts.
        """
        p = placement or self.target
        assert p.meta is not None
        if self._ep_group is None or not p.layers:
            return
        m = p.meta
        if m.num_physical_experts <= m.num_logical_experts:
            return  # no redundant slots to fill
        if layer_ids is None:
            layer_ids = sorted(p.layers)
        if not layer_ids:
            return
        self._move(layer_ids, self._base_only_metadata(p), m, initial=True, placement=p)
        # fill_redundant's migration is highly asymmetric: only base-holder ranks
        # send and only redundant-holder ranks receive (trivial placement clusters
        # redundant slots on the last ranks), so ranks with no migration work return
        # from migrate_and_commit_chunk immediately (RCCL: no P2P to wait for;
        # the MoRI communicators fence every layer). Without a barrier they race
        # ahead into the warmup forward while the migrating ranks are still running
        # P2P. Barrier so all ranks finish migration before any proceeds.
        p.communicator.barrier()
        logger.info(
            "EPLB fill_redundant: initialized %d redundant slots/layer across "
            "%d layers",
            m.num_physical_experts - m.num_logical_experts,
            len(layer_ids),
        )

    def _drain_async_discard(self) -> None:
        """Cancel a rebalance in flight in the background, its remaining
        layers not applied (before reset / restore / an offline rebalance)."""
        if self._async is not None:
            self._async.discard()

    def close(self, *, timeout: float | None = None) -> None:
        """Stop the background async EPLB worker, close the communicators,
        and finalize any open move-listener announcements.

        Waits for the worker thread to exit before tearing down any
        communicator (or returning to callers that destroy process groups).
        If ``timeout`` expires while the worker is still alive, keeps the
        communicators open and re-raises ``TimeoutError`` to avoid tearing
        down active handles under a running worker thread.
        """
        if self._async is not None:
            self._async.close(timeout=timeout)
            self._async = None
        for p in self.placements:
            # Drop tensor views before freeing the backing VMM/fabric slabs.
            p.temp_slots = []
            p.temp = None
            for w in p.weights.values():
                w.staging = None
            comm = p.communicator
            p.communicator = None
            if comm is not None:
                try:
                    comm.close()
                except Exception:
                    logger.exception(
                        "EPLB: closing the %smigration communicator failed", p.label
                    )

    def _disarm(self) -> None:
        """Back before the decode arm point: the schedule holds until the
        group has run that much real load again (armed at once without one)."""
        self._armed = (
            self.decode_arm_tokens == _NEVER_ARMS
            and self.decode_arm_forwards == _NEVER_ARMS
        )
        self._real_forwards = 0
        self._group_tokens_seen = 0

    def _reset_load_statistics(self) -> None:
        """Drop every placement's load window and its policy's own
        statistics, which the policy reads through its placement now live;
        the routes record the load again."""
        for p in self.placements:
            p.monitor.reset()
            p.monitor.set_recording(True)
            p.policy.stop(p.monitor)
            p.policy.start(p.monitor, p.meta)

    def _start_again(self) -> None:
        """Forget the load seen so far and a rebalance under way."""
        self._reset_load_statistics()
        self._gen = self._entrypoint()
        self._rebalancing_stopped = False
        for p in self.placements:
            p.rebalance_count, p.stop_reason = 0, None
        self._disarm()

    def reset_placement(self) -> None:
        """The expert weights are where a checkpoint load leaves them again
        (one was written into them in place): back to the initial
        placement, without the load seen so far or a migration under way.
        Collective on the EP group, as `fill_redundant` is."""
        self._drain_async_discard()
        assert self.live_metadata is not None
        for p in self.placements:
            m = p.meta
            assert m is not None
            m.update(p.initial_metadata(), list(range(m.num_layers)))
            # A commit as any other (add_commit_listener): nothing is moved here.
            for layer_id in sorted(p.layers):
                self._committed(layer_id)
        self._start_again()
        for p in self.placements:
            self.fill_redundant(placement=p)
        logger.info("EPLB placement reset to the initial one: the weights were loaded")

    def restore_placement(self) -> list[str]:
        """Undo what EPLB did to the expert weights since their load: every
        expert moves back where the initial placement has it, by the migration
        a rebalance uses (collective on the EP group; no forward runs). The
        chunks a rebalance under way had left are dropped. Returns what was
        undone."""
        self._drain_async_discard()
        assert self.live_metadata is not None
        moved = []
        for p in self.placements:
            m = p.meta
            assert m is not None
            initial = p.initial_metadata()
            was, now = m.physical_to_logical_map, initial.physical_to_logical_map
            ids = [i for i in sorted(p.layers) if not torch.equal(was[i], now[i])]
            if ids:
                self._move(ids, m, initial, placement=p)
            moved.append((p, ids))
        if any(ids for _, ids in moved):
            # As after fill_redundant: no rank goes on while one still copies.
            self.target.communicator.barrier()
        self._start_again()
        undone = []
        for p, ids in moved:
            logger.info("EPLB moved the experts of %d %slayers back", len(ids), p.label)
            if ids:
                undone.append(
                    f"EPLB: the experts of {len(ids)} {p.label}layers are back "
                    "where loaded"
                )
        return undone

    @property
    def rebalance_count(self) -> int:
        """The target's rebalances."""
        return self.target.rebalance_count

    @property
    def last_balancedness(self) -> float | None:
        """The target's balancedness at its last gate."""
        return self.target.last_balancedness

    @property
    def rebalancing_stopped(self) -> bool:
        return self._rebalancing_stopped

    @property
    def armed(self) -> bool:
        return self._armed

    def on_forward_pass_end(
        self,
        local_has_prefill: bool,
        dp_any_has_prefill: bool | None = None,
        dp_group_tokens: int | None = None,
    ) -> None:
        # Once stopped there is nothing left to schedule, so skip the per-step
        # has-prefill reduction too. The stop latches on the same step on every
        # rank (rebalance counts move in lockstep), so all ranks skip it together.
        if not self.enabled or self._rebalancing_stopped:
            return

        # Commit a layer the background worker has ready on every EP rank, on
        # every forward (prefill or decode) so a rebalance in flight drains
        # fast; the schedule holds until it is done.
        if self._async is not None and self._async.poll():
            return

        if self.decode_stats:
            self._decode_step(dp_group_tokens)
            return

        # Resolve a migration-group-uniform has-prefill flag.
        if self._dp_is_migration_group and dp_any_has_prefill is not None:
            # DP group == migration group: reuse the DP sync's has-prefill OR for
            # free (no extra collective).
            has_prefill = dp_any_has_prefill
        else:
            # OR the local has-prefill flag over exactly the migration collective
            # (the group the rebalance actually runs on).
            has_prefill = self.target.communicator.any_rank(local_has_prefill)

        if not has_prefill:
            # Pure-decode step across the migration group: do not advance.
            return
        next(self._gen)

    def _decode_step(self, dp_group_tokens: int | None) -> None:
        """One forward of the decode-stats schedule (ATOM_EPLB_DECODE_STATS).

        ``dp_group_tokens``: the step's real scheduled tokens summed over the
        DP group, from the step's DP all_gather -- the same number on every
        rank, so arming and every advance happen on the same step everywhere.
        It spans the migration group only when the DP group is that group,
        which EPLB init checks (`_check_decode_stats_group`)."""
        if dp_group_tokens is None or not self._dp_is_migration_group:
            raise RuntimeError(
                "ATOM_EPLB_DECODE_STATS needs the DP group to be the EPLB "
                "migration group and the step's DP sync "
                f"(dp_is_migration_group={self._dp_is_migration_group}, "
                f"dp_group_tokens={dp_group_tokens})"
            )
        tokens = int(dp_group_tokens)
        if tokens <= 0:
            # No real rows anywhere in the group (KV receive, idle DP dummies):
            # not a step of the schedule.
            return
        self._real_forwards += 1
        if self._armed:
            next(self._gen)
            return
        self._group_tokens_seen += tokens
        if (
            self._group_tokens_seen < self.decode_arm_tokens
            and self._real_forwards < self.decode_arm_forwards
        ):
            return
        self._armed = True
        self._reset_load_statistics()
        logger.info(
            "EPLB armed by real decode load: %d group tokens over %d real-token "
            "forwards; load window reset, first rebalance after %d real-token "
            "forwards",
            self._group_tokens_seen,
            self._real_forwards,
            max(1, self.rebalance_interval // 4),
        )

    def add_commit_listener(self, listener: Callable[[int], None]) -> None:
        """``listener(layer_id)`` after each layer's placement commits, on the
        stream the migration ran on, before any later forward reads it."""
        self._commit_listeners.append(listener)

    def add_move_listener(
        self,
        before: Callable[[dict], None],
        after: Callable[[dict, dict, bool], None],
    ) -> None:
        """``before(layers)`` ahead of the first byte a migration moves
        (``layers``: {layer id: its module}), ``after(layers, rows, initial)``
        once its last layer committed, its copies queued on the current
        stream: ``rows`` is {layer id: physical -> logical}, ``initial``
        whether they are where a load leaves them, replicas filled. Added
        before the runtime is initialized, it hears the first fill too."""
        self._move_listeners.append((before, after))

    def set_start_placement(self, placement: dict) -> None:
        """Where the experts of some layers already are ({layer id: physical
        -> logical}, the same on every rank), not where a load leaves them:
        said before the runtime is initialized, which takes them as they are."""
        self._start_placement = placement

    def trigger_offline_rebalance(self, reason: str = "manual") -> None:
        if not self.enabled:
            return
        logger.info("EPLB offline rebalance triggered: reason=%s", reason)
        # Cancel/drain any in-flight async rebalance before submitting a new
        # offline plan so move listeners and worker state stay consistent.
        self._drain_async_discard()
        for p in self.placements:
            # Update balancedness state even on the force path for observability.
            physical_load = p.monitor.dump_global_physical_load()
            if physical_load is not None:
                self._compute_balancedness_and_update(physical_load, placement=p)
            for _ in self._execute_rebalance(placement=p):
                pass  # drain generator synchronously
            if self._async is not None:
                self._async.finish()

    def _entrypoint(self):
        # vllm-style warm start: the first LIVE rebalance fires after a quarter
        # of the interval (equivalent to vllm initializing its rearrangement
        # step counter to 3/4 of the interval), so balancing on real traffic
        # kicks in early. The placement stays the one it started from (trivial
        # round-robin, or the one `set_start_placement` gave) until this first
        # real-load rebalance
        first_window = max(1, self.rebalance_interval // 4)
        for _ in range(first_window):
            yield
        # Each point rebalances every placement not yet done, each on its own
        # window and count: one skipped (an empty window, its gate) does not
        # count, so it may still need points after another's last one. The
        # schedule runs until every placement is done.
        while not self._schedule_done():
            for p in self.placements:
                if not p.done(self.max_rebalances):
                    yield from self._rebalance(placement=p)
                    # Its last point: stop its record now, not when the
                    # others (e.g. a draft still skipping empty windows)
                    # are done too.
                    if p.stop_reason is None and p.done(self.max_rebalances):
                        self._stop_placement(
                            p,
                            f"ATOM_EPLB_MAX_REBALANCES={self.max_rebalances} "
                            "reached",
                        )
            if self._schedule_done():
                break
            for _ in range(self.rebalance_interval):
                yield
        if not self._rebalancing_stopped:
            self._stop_rebalancing(
                f"ATOM_EPLB_MAX_REBALANCES={self.max_rebalances} reached"
            )
        # Never finish: a caller that still advances the generator idles here.
        while True:
            yield

    def _schedule_done(self) -> bool:
        """Every placement rebalances no more (`ExpertPlacement.done`)."""
        return all(p.done(self.max_rebalances) for p in self.placements)

    def _stop_placement(self, p: ExpertPlacement, reason: str) -> None:
        """``p``'s policy has nothing more to place (``reason``): its
        statistics are read no more (its routes stop recording them), and
        the whole schedule stops unless another placement still needs
        points."""
        p.stop_reason = reason
        p.policy.stop(p.monitor)
        p.monitor.set_recording(False)
        if self._schedule_done():
            self._stop_rebalancing(reason)
            return
        logger.info(
            "EPLB %splacement stopped after %d rebalances (%s); the other "
            "placements go on",
            p.label,
            p.rebalance_count,
            reason,
        )

    def _stop_rebalancing(self, reason: str) -> None:
        self._rebalancing_stopped = True
        for p in self.placements:
            if p.stop_reason is None:
                p.stop_reason = reason
                p.policy.stop(p.monitor)
            # No plan reads the load again: the routes stop recording it.
            p.monitor.set_recording(False)
        logger.info(
            "EPLB stopped after %d rebalances (%s); the current expert "
            "placement is kept from now on",
            self.rebalance_count,
            reason,
        )

    def _rebalance(self, *, placement: ExpertPlacement | None = None):
        """Periodic rebalance generator of ``placement`` (the target's by
        default); the balancedness gate applies to gated policies only.

        Yields 0 times in Phase 1 (C/D/E not yet implemented). When chunked
        migration is added, this will yield between chunks so a forward pass
        can run in between:
            for chunk in self._chunk_layers(...):
                yield
                migrate_and_commit(new_meta, layer_ids=chunk)
        """
        p = placement or self.target
        if not p.policy.gated:
            yield from self._execute_rebalance(placement=p)
            return
        physical_load = p.monitor.dump_global_physical_load()
        if physical_load is None:
            return
        # One host readback for both the balancedness and the has-load flag.
        balancedness, has_load = self._compute_balancedness_stats(
            physical_load, placement=p
        )
        # The window holds no real (non-dummy pure-prefill) load, e.g. only
        # warm-up/dummy steps ran: a plan from zeros is meaningless, and with
        # ATOM_EPLB_MAX_REBALANCES it would freeze that placement for good.
        # Skip without counting and without recording its balancedness. The
        # flag comes from the all-reduced load, so every rank agrees.
        if not has_load:
            logger.info("EPLB %sgate @interval: window has no load -> SKIP", p.label)
            return
        p.last_balancedness = balancedness
        if not self._balancedness_needs_rebalance(balancedness, placement=p):
            return
        yield from self._execute_rebalance(placement=p)

    def _execute_rebalance(self, *, placement: ExpertPlacement | None = None):
        """Generator: run one rebalance of ``placement`` (the target's by
        default; rearrange + chunked migrate/commit), yielding between chunks
        so a forward pass can run in between.

        In synchronous mode (``use_async=False``), migration runs on the
        default/current stream (aligned with SGLang & vLLM) so weight updates
        queue naturally after the last forward pass without overwriting live
        expert weights mid-read. In asynchronous mode (``use_async=True``),
        ``AsyncEplbWorker`` overlaps peer-to-peer transfers on a dedicated CUDA
        stream into a double-buffered receive ring buffer while the main thread
        commits each ready layer on the default stream between forward steps.
        A move listener that needs a chunk written waits for the device itself.
        """
        p = placement or self.target
        plan = self._plan(placement=p)
        if plan is None:
            return
        if not plan.layer_ids:
            self._stop_placement(p, plan.stop_reason)
            return
        p.rebalance_count += 1
        yield from self._execute_runtime_rebalance(plan, placement=p)

    def _plan(
        self, *, placement: ExpertPlacement | None = None
    ) -> PlacementPlan | None:
        """The next placement of ``placement`` (the target's by default) from
        its policy, or None (skipped, not counted)."""
        p = placement or self.target
        assert p.meta is not None
        if self._ep_group is None:
            logger.warning("EPLB rebalance skipped: EP process group is unavailable")
            return None
        return p.policy.plan(
            p.monitor,
            PlanContext(
                live=p.meta,
                moe_layers=p.layers,
                num_nodes=self._nnodes,
                dp_size=self.replica_spread[0],
            ),
        )

    def _execute_runtime_rebalance(
        self, plan: PlacementPlan, *, placement: ExpertPlacement | None = None
    ):
        p = placement or self.target
        new_meta = self._new_metadata(
            plan.physical_to_logical,
            plan.logical_to_physical,
            plan.replica_count,
            placement=p,
        )
        if plan.logical_load is not None:
            self._log_rebalance_metrics(
                rc=p.rebalance_count,
                logical_load=plan.logical_load,
                logcnt=plan.replica_count,
                placement=p,
            )
        yield from self._migrate(
            new_meta, plan.layer_ids, rearrange_ms=plan.rearrange_ms, placement=p
        )

    def _new_metadata(
        self,
        p2l: torch.Tensor,
        l2p: torch.Tensor,
        logcnt: torch.Tensor,
        *,
        placement: ExpertPlacement | None = None,
    ) -> ExpertLocationMetadata:
        live = (placement or self.target).meta
        assert live is not None
        return ExpertLocationMetadata.from_rebalance_result(
            physical_to_logical_map=p2l,
            logical_to_physical_map=l2p,
            logical_replica_count=logcnt,
            ep_size=live.ep_size,
            ep_rank=live.ep_rank,
            max_num_replicas=live.max_num_replicas,
        )

    def _migrate(
        self,
        new_meta: ExpertLocationMetadata,
        layer_ids: list[int],
        *,
        rearrange_ms: float,
        placement: ExpertPlacement | None = None,
    ):
        """Generator: migrate ``layer_ids`` of ``placement`` (the target's by
        default) to ``new_meta`` in chunks, yielding between chunks so a
        forward pass can run in between.

        When ``use_async=True``, submits the layer sequence to the background
        ``AsyncEplbWorker`` (non-blocking); ``on_forward_pass_end`` consumes one
        layer per step on the main thread until all layers are committed.
        """

        p = placement or self.target
        assert p.meta is not None
        _rc = p.rebalance_count
        _ep_rank = p.meta.ep_rank
        if self._async is not None:
            self._async.submit(p, new_meta, layer_ids, rearrange_ms=rearrange_ms)
            yield
            return
        chunk_size = max(1, int(self._rebalance_layers_per_chunk))
        num_chunks = (len(layer_ids) + chunk_size - 1) // chunk_size
        logger.info(
            "EPLB %srebalance #%d ep_rank=%d: rearrange=%.1fms; migrating %d "
            "layers in %d chunks (size=%d)",
            p.label,
            _rc,
            _ep_rank,
            rearrange_ms,
            len(layer_ids),
            num_chunks,
            chunk_size,
        )

        for start in range(0, len(layer_ids), chunk_size):
            chunk = layer_ids[start : start + chunk_size]
            yield
            # The chunk's old placement is still live here; the commits below
            # rewrite it in place.
            p.policy.before_layers_commit(chunk)
            _tc = time.perf_counter()
            # Reuses the pre-allocated single-layer temp buffers (allocated once
            # at init) across every layer/rebalance: unplaced layers make no
            # serving-time allocation (no OOM spike), while IOD-placed layers use
            # AITER `read_experts` / `write_experts` temporaries bounded at
            # 256 MiB per layer. Each layer's migrate+commit finishes before the
            # next reuses them. Same approach as vllm's shared weights_buffer.
            self._move(chunk, p.meta, new_meta, placement=p)
            _chunk_ms = (time.perf_counter() - _tc) * 1000.0
            logger.info(
                "EPLB %srebalance #%d ep_rank=%d chunk %d/%d layers=%s "
                "migrate=%.1fms",
                p.label,
                _rc,
                _ep_rank,
                start // chunk_size + 1,
                num_chunks,
                chunk,
                _chunk_ms,
            )

    def _log_rebalance_metrics(
        self,
        *,
        rc: int,
        logical_load: torch.Tensor,
        logcnt: torch.Tensor,
        placement: ExpertPlacement | None = None,
    ) -> None:
        """Log the NEW plan's characteristics (ep_rank 0 only; identical across
        ranks) for sizing num_redundant / choosing placement policy:
          - replicated_experts: how many (layer, logical) slots got >1 replica.
          - traffic_to_replicated: fraction of load hitting replicated (logcnt>1)
            experts. The CEILING of any locality-first dispatch benefit, since
            non-replicated experts have a single slot and no dispatch choice.

        The live placement's per-GPU balancedness (the gate metric) is logged
        by the gate (_need_rebalance) for the same window.

        Diagnostic only: never raises into the rebalance path.
        """
        p = placement or self.target
        assert p.meta is not None
        if p.meta.ep_rank != 0:
            return
        try:
            ll = logical_load.detach().to("cpu", torch.float32)
            logcnt_cpu = logcnt.detach().to("cpu")
            redundant_mask = logcnt_cpu > 1
            total = float(ll.sum().item())
            frac = float(ll[redundant_mask].sum().item()) / total if total > 0 else 0.0
            num_redundant = int(redundant_mask.sum().item())

            # New-plan characteristics only. The live placement's per-GPU
            # balancedness is logged by the gate (_need_rebalance).
            logger.info(
                "EPLB %srebalance #%d metrics: replicated_experts=%d/%d "
                "(%.1f/layer), traffic_to_replicated=%.4f",
                p.label,
                rc,
                num_redundant,
                logcnt_cpu.numel(),
                num_redundant / logcnt_cpu.shape[0],
                frac,
            )
        except Exception as exc:  # noqa: BLE001  # pragma: no cover - diagnostic only
            logger.warning("EPLB rebalance #%d metrics calc failed: %s", rc, exc)

    def _need_rebalance(self, physical_load: torch.Tensor) -> bool:
        balancedness = self._compute_balancedness_and_update(physical_load)
        return self._balancedness_needs_rebalance(balancedness)

    def _balancedness_needs_rebalance(
        self, balancedness: float, *, placement: ExpertPlacement | None = None
    ) -> bool:
        label = (placement or self.target).label
        if balancedness >= self.rebalance_min_balancedness:
            logger.info(
                "EPLB %sgate @interval: balancedness=%.3f >= threshold=%.3f -> SKIP",
                label,
                balancedness,
                self.rebalance_min_balancedness,
            )
            return False
        logger.info(
            "EPLB %sgate @interval: balancedness=%.3f < threshold=%.3f -> REBALANCE",
            label,
            balancedness,
            self.rebalance_min_balancedness,
        )
        return True

    def _compute_balancedness_and_update(
        self, physical_load: torch.Tensor, *, placement: ExpertPlacement | None = None
    ) -> float:
        p = placement or self.target
        balancedness = self._compute_balancedness(physical_load, placement=p)
        p.last_balancedness = balancedness
        return balancedness

    def _compute_balancedness(
        self, physical_load: torch.Tensor, *, placement: ExpertPlacement | None = None
    ) -> float:
        return self._compute_balancedness_stats(physical_load, placement=placement)[0]

    def _compute_balancedness_stats(
        self, physical_load: torch.Tensor, *, placement: ExpertPlacement | None = None
    ) -> tuple[float, bool]:
        """Return (balancedness, has_load) of the window of ``placement``
        (the target's by default) with ONE host readback.

        has_load: whether the (globally reduced) window holds any load at all.
        """
        # Per-GPU balancedness of the live placement on THIS window, from the
        # MEASURED per-physical-slot load: sum each GPU's contiguous slot block
        # into a per-(layer, GPU) load, take per-layer mean/max over GPUs, then
        # aggregate over layers (agg='min' = worst layer, 'mean' = average).
        # Measured load means replica traffic is already split across GPUs -- no
        # logical->physical projection, no replica double-counting. GPU is the
        # bottleneck unit (ranks sync at combine), so this is the balancedness
        # that actually reflects whether a rebalance would help.
        load_f = physical_load.to(torch.float32)
        num_l, num_p = load_f.shape
        p = placement or self.target
        meta = p.meta
        ep = int(meta.ep_size) if meta is not None else 0
        if ep <= 0 or num_p % ep != 0:
            # No per-GPU view: balancedness 0.0 (always rebalance a loaded
            # window); only the has-load flag needs the device.
            return 0.0, bool((load_f != 0).any().item())
        perg = load_f.view(num_l, ep, num_p // ep).sum(dim=2)
        per_layer_max = perg.max(dim=1).values
        per_layer_mean = perg.mean(dim=1)
        nonzero = per_layer_max > 0
        # torch.where with a safe denominator, not boolean indexing: no
        # data-dependent shape, so no implicit sync before the readback below.
        safe_max = torch.where(nonzero, per_layer_max, torch.ones_like(per_layer_max))
        per_layer_bal = torch.where(
            nonzero, per_layer_mean / safe_max, torch.ones_like(per_layer_mean)
        )
        if self.rebalance_balancedness_agg == "mean":
            # Average only the rows of the layers this placement places: the
            # rows below them (dense layers; under the draft placement, the
            # target's layer ids) record no load and would count as balanced.
            # 'min' is unaffected (such a row is 1.0).
            owned = sorted(i for i in p.layers if i < num_l)
            if owned and len(owned) < num_l:
                per_layer_bal = per_layer_bal[
                    torch.tensor(owned, device=per_layer_bal.device)
                ]
            balancedness = per_layer_bal.mean()
        else:
            balancedness = per_layer_bal.min()
        has_load = nonzero.any()
        balancedness_value, has_load_value = (
            torch.stack((balancedness, has_load.to(balancedness.dtype))).cpu().tolist()
        )
        return float(balancedness_value), bool(has_load_value)


def get_eplb_manager(
    *,
    enabled: bool,
    monitor: ExpertLoadMonitor,
    rebalance_interval: int,
    rebalance_min_balancedness: float,
    rebalance_balancedness_agg: str,
    placement_policy: str = "naive",
    communicator: str = "rccl",
    use_async: bool = False,
    slot_order: str = "none",
) -> EPLBManager:
    global _MANAGER, _PLACED_LAYERS
    if (
        _MANAGER is None
        or _MANAGER.enabled != enabled
        or _MANAGER.monitor is not monitor
        or _MANAGER.monitor.window_size != monitor.window_size
        or _MANAGER.rebalance_interval != int(rebalance_interval)
        or _MANAGER.rebalance_min_balancedness != float(rebalance_min_balancedness)
        or _MANAGER.rebalance_balancedness_agg
        != str(rebalance_balancedness_agg).lower()
        or _MANAGER.placement_policy != str(placement_policy).lower().strip()
        or _MANAGER.communicator_name != communicator
        or _MANAGER.use_async != use_async
        or _MANAGER.slot_order != slot_order
    ):
        if _MANAGER is not None:
            _MANAGER.close()
        _MANAGER = EPLBManager(
            enabled=enabled,
            monitor=monitor,
            rebalance_interval=rebalance_interval,
            rebalance_min_balancedness=rebalance_min_balancedness,
            rebalance_balancedness_agg=rebalance_balancedness_agg,
            placement_policy=placement_policy,
            communicator=communicator,
            use_async=use_async,
            slot_order=slot_order,
        )
        # The layers the manager before placed route by it no more.
        _PLACED_LAYERS = {}
    return _MANAGER


def _get_configured_eplb_manager() -> EPLBManager | None:
    cfg = get_current_atom_config()
    if not getattr(cfg, "eplb_enable", False):
        return None
    monitor = get_expert_load_monitor(
        enabled=True, window_size=cfg.eplb_config.load_window_size
    )
    return get_eplb_manager(
        enabled=True,
        monitor=monitor,
        rebalance_interval=cfg.eplb_config.rebalance_interval,
        rebalance_min_balancedness=cfg.eplb_config.rebalance_min_balancedness,
        rebalance_balancedness_agg=cfg.eplb_config.rebalance_balancedness_agg,
        placement_policy=cfg.eplb_config.placement_policy,
        communicator=cfg.eplb_config.communicator,
        use_async=cfg.eplb_config.use_async,
        slot_order=cfg.eplb_config.slot_order,
    )


def add_eplb_move_listener(
    before: Callable[[dict], None], after: Callable[[dict, dict, bool], None]
) -> None:
    """``EPLBManager.add_move_listener`` on this process's manager, if EPLB
    runs: before `initialize_eplb_runtime`, to hear its first fill."""
    manager = _get_configured_eplb_manager()
    if manager is not None:
        manager.add_move_listener(before, after)


def set_eplb_start_placement(placement: dict) -> None:
    """``EPLBManager.set_start_placement`` on this process's manager, if EPLB
    runs: before `initialize_eplb_runtime`."""
    manager = _get_configured_eplb_manager()
    if manager is not None:
        manager.set_start_placement(placement)


def initialize_eplb_runtime(owner: Any) -> EPLBManager | None:
    """Initialize manager-owned EPLB runtime state before warmup/capture.

    Returns None when EPLB is disabled. When enabled, binds the runtime owner
    and builds ExpertLocationMetadata fail-loud: a misconfiguration (no EP MoE
    layers / no EP group) raises here at startup rather than silently no-op'ing.
    """
    manager = _get_configured_eplb_manager()
    if manager is None:
        return None
    manager.bind_runtime_owner(owner)
    return manager


def reset_eplb_placement() -> None:
    """`EPLBManager.reset_placement` of this process's manager, if EPLB runs."""
    if _MANAGER is not None and _MANAGER.enabled:
        _MANAGER.reset_placement()


def restore_eplb_placement() -> list[str]:
    """`EPLBManager.restore_placement` of this process's manager ([]: no EPLB)."""
    if _MANAGER is not None and _MANAGER.enabled:
        return _MANAGER.restore_placement()
    return []


def close_eplb_manager() -> None:
    """Close and clear this process's EPLB manager (worker thread + MoRI comm)."""
    global _MANAGER
    manager = _MANAGER
    _MANAGER = None
    _bind_placed_layers(())
    if manager is not None:
        manager.close()


def trigger_eplb_profile_rearrange() -> None:
    """Force one full rebalance (migrate + commit) immediately, off the periodic
    schedule and ignoring the balancedness gate.

    NOTE: This is NOT wired into the serving path anymore (see model_runner).
    Kept for manual/debug use only; real load-aware
    balancing happens at the first live rebalance (interval/4 forwards in).
    """
    manager = _get_configured_eplb_manager()
    if manager is None:
        return
    manager.trigger_offline_rebalance(reason="profile")


def with_eplb_forward_monitor(fn):
    # Resolve once on the first call: if EPLB is disabled at that point the
    # inner function is replaced with a direct pass-through so subsequent calls
    # pay no overhead. _MANAGER and its live_metadata are set by
    # initialize_eplb_runtime() during model runner init, which always precedes
    # the first forward pass, so the hot path never re-binds the owner.
    resolved_manager: list[EPLBManager | None] = []

    @wraps(fn)
    def wrapper(self, batch, *args, **kwargs):
        if not resolved_manager:
            resolved_manager.append(_MANAGER)
        manager = resolved_manager[0]
        # Pass through when EPLB is off, or defensively if init never bound
        # metadata (should not happen — init is fail-loud).
        if manager is None or manager.live_metadata is None:
            return fn(self, batch, *args, **kwargs)
        # Every placement's window moves on the same passes (a drafter's
        # layers run inside this forward too).
        placements = manager.placements
        for p in placements:
            p.monitor.on_forward_start()
        # A forward that raises commits no load and advances no schedule, and
        # its exception propagates as raised: it may have failed before
        # publishing the step's DP sync (`step_dp_sync` then missing or the
        # last step's) or before every rank reached the step's collectives.
        output = fn(self, batch, *args, **kwargs)
        is_dummy_run = batch.is_dummy_run
        # Pure-prefill = has prefill tokens and no decode tokens (batches are
        # not mixed today; the decode==0 check also future-proofs the TODO
        # mixed batch). Local per-rank signal -- no DP sync needed, since only
        # the (non-collective) window commit is gated; the step still advances.
        prefill_tokens = batch.total_tokens_num_prefill
        decode_tokens = batch.total_tokens_num_decode
        is_pure_prefill = prefill_tokens > 0 and decode_tokens == 0
        # The step's DP sync (`ModelRunner.prepare_model`), the same on
        # every rank: its prefill OR gates the prefill schedule, its token
        # row the decode-stats one.
        sync = self.step_dp_sync
        local_has_prefill = prefill_tokens > 0
        dp_any_has_prefill = None if sync is None else sync.any_rank_has_prefill
        # ATOM_EPLB_DECODE_STATS: the DP group's real scheduled tokens. A
        # dummy forward (start-up warm-up, the chunk-size sweep) carries
        # rows on every rank at once but no request: neither load nor a
        # step. An idle DP rank's step is not a dummy forward (it schedules
        # 0 tokens and reads the group's real ones), so every rank commits
        # and advances on the same steps.
        dp_group_tokens = None
        if is_dummy_run:
            dp_group_tokens = 0
        elif manager.decode_stats and sync is not None:
            dp_group_tokens = int(sync.scheduled_tokens_per_dp_rank.sum())
        # Recording gate commits clean load on pure-prefill only (local op);
        # with ATOM_EPLB_DECODE_STATS on every step the DP group ran tokens;
        # a pass observer gets the pass's token counts.
        for p in placements:
            p.monitor.on_forward_end(
                is_dummy_run,
                is_pure_prefill,
                dp_group_tokens or 0,
                prefill_tokens,
                decode_tokens,
            )
        # Step gate advances on prefill ACTIVITY (has-prefill), reduced to a
        # group-uniform flag. Coincides with the pure-prefill commit above
        # under the no-mixed-batch invariant (see on_forward_pass_end).
        # With ATOM_EPLB_DECODE_STATS on the DP group's real tokens instead.
        manager.on_forward_pass_end(
            local_has_prefill,
            dp_any_has_prefill,
            dp_group_tokens=dp_group_tokens,
        )
        return output

    return wrapper


def eplb_map_logical_to_physical(
    layer: Any, topk_ids: torch.Tensor, gathered: bool = False
) -> torch.Tensor:
    """Remap router logical expert ids to physical slot ids for EP dispatch.

    Returns topk_ids unchanged where EPLB does not place ``layer``
    (`_PLACED_LAYERS`: EPLB off, a layer past the placed ones, a drafter's
    without ``include_draft_layers``), so callers need no EPLB-awareness
    guard. A logical expert maps to this rank's local replica when it owns
    one (dispatch[e] >= 0), else (sentinel -1) spreads across replicas per
    token (Knuth hash of token index; `gathered`: see `_replica_spread`).
    """
    placement = _PLACED_LAYERS.get(layer)
    if placement is None:
        return topk_ids
    meta = placement.meta
    layer_id = layer.layer_id
    dispatch = meta.logical_to_rank_dispatch_physical_map[layer_id].to(
        device=topk_ids.device
    )
    num_logical = int(dispatch.numel())
    id_delta = int(meta.num_physical_experts - meta.num_logical_experts)
    topk_i64 = topk_ids.to(torch.int64)
    valid = (topk_i64 >= 0) & (topk_i64 < num_logical)
    safe_logical = torch.where(valid, topk_i64, torch.zeros_like(topk_i64))
    mapped = dispatch[safe_logical]  # local physical slot, or -1 (forced remote)
    # Forced-remote (-1): pick a replica per token (deterministic Knuth hash).
    l2p = meta.logical_to_physical_map[layer_id].to(device=topk_ids.device)
    cnt = meta.logical_replica_count[layer_id].to(device=topk_ids.device)
    dp_size, dp_rank = _replica_spread(gathered)
    token_idx = (
        torch.arange(topk_i64.numel(), device=topk_i64.device).reshape(topk_i64.shape)
        // topk_ids.shape[-1]
    ) * dp_size + dp_rank
    replica_idx = ((token_idx * 2654435769) & 0xFFFFFFFF) % cnt[safe_logical].clamp(
        min=1
    )
    remote = l2p[safe_logical, replica_idx]
    mapped = torch.where(mapped >= 0, mapped, remote).to(topk_ids.dtype)
    shifted_tail = (topk_i64 + id_delta).to(topk_ids.dtype)
    tail_or_invalid = torch.where(topk_i64 >= num_logical, shifted_tail, topk_ids)
    return torch.where(valid, mapped, tail_or_invalid)


def record_eplb_expert_load(layer: Any, topk_physical: torch.Tensor) -> None:
    """Record per-physical-slot token counts into the load window of the
    placement EPLB places ``layer`` by (none: not placed, nothing recorded)."""
    placement = _PLACED_LAYERS.get(layer)
    if placement is None:
        return
    placement.monitor.record(
        layer_id=layer.layer_id,
        topk_physical=topk_physical,
        num_physical=placement.meta.num_physical_experts,
    )


if _EPLB_HAS_TRITON:

    @triton.jit
    def _eplb_map_ids(
        lid,  # int64 logical ids; < 0 (pad) kept, >= num_logical: tail
        row,  # the ids' row, for the forced-remote spread
        mask,  # lanes to load for
        dispatch_ptr,
        l2p_ptr,
        cnt_ptr,
        num_logical,
        id_delta,
        R,
        dp_size,
        dp_rank,
    ):
        """Logical -> physical ids, as `eplb_map_logical_to_physical`."""
        valid = (lid >= 0) & (lid < num_logical)
        is_tail = lid >= num_logical
        safe_lid = tl.where(valid, lid, 0)
        # dispatch: this rank's local physical slot, or -1 => forced remote.
        mapped = tl.load(dispatch_ptr + safe_lid, mask=mask & valid, other=0).to(
            tl.int64
        )
        # Forced-remote (mapped < 0): spread this rank's tokens across the
        # expert's replicas at TOKEN granularity via a deterministic Knuth
        # multiplicative hash of the row's index across the DP group --
        # each DP rank routes its own rows, so its row r is r * dp_size +
        # dp_rank (cudagraph-safe, no RNG/counter).
        need_spread = valid & (mapped < 0)
        cnt = tl.load(cnt_ptr + safe_lid, mask=mask & valid, other=1).to(tl.int64)
        cnt = tl.maximum(cnt, 1)
        token_idx = row.to(tl.int64) * dp_size + dp_rank
        replica_idx = ((token_idx * 2654435769) & 0xFFFFFFFF) % cnt
        remote = tl.load(
            l2p_ptr + safe_lid * R + replica_idx, mask=mask & need_spread, other=0
        ).to(tl.int64)
        mapped = tl.where(need_spread, remote, mapped)
        # valid -> mapped; tail -> lid + id_delta; invalid(<0) -> lid (keep)
        return tl.where(valid, mapped, tl.where(is_tail, lid + id_delta, lid))

    @triton.jit
    def _eplb_route_kernel(
        ids_ptr,  # [rows, TOP_K]    logical routed ids (in dtype)
        w_ptr,  # [rows, TOP_K]      routed weights (NUM_SHARED only)
        out_ids_ptr,  # [rows, TOP_K + NUM_SHARED] physical ids (in dtype)
        out_w_ptr,  # [rows, TOP_K + NUM_SHARED]   weights (NUM_SHARED only)
        dispatch_ptr,  # [num_logical]  this rank's logical->local physical, or -1
        l2p_ptr,  # [num_logical*R]     logical->physical replicas (-1 padded)
        cnt_ptr,  # [num_logical]       replica count per logical
        load_ptr,  # [num_physical]     _cur_pass_count[layer_id] (RECORD only)
        num_logical,
        id_delta,
        num_physical,
        R,
        numel,
        shared_base,
        shared_weight,
        dp_size,  # a row's replica-spread index is row * dp_size + dp_rank
        dp_rank,
        record_on_ptr,  # [1] int32: record only while != 0 (RECORD only)
        BLOCK: tl.constexpr,
        TOP_K: tl.constexpr,
        NUM_SHARED: tl.constexpr,  # shared columns appended after the routed
        MAP: tl.constexpr,  # logical -> physical (EPLB owns the layer)
        RECORD: tl.constexpr,
        NUM_BINS: tl.constexpr,  # next_pow2(num_physical + 1); last bins hold oob
    ):
        width = TOP_K + NUM_SHARED
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < numel
        row = offs // width
        col = offs % width
        routed = col < TOP_K
        lid = tl.load(ids_ptr + row * TOP_K + col, mask=mask & routed, other=-1).to(
            tl.int64
        )
        if NUM_SHARED > 0:
            # A pad row (routed to -1 throughout) takes no shared expert either.
            pad = tl.load(ids_ptr + row * TOP_K, mask=mask & ~routed, other=-1) < 0
            shared_lid = tl.where(pad, -1, shared_base + col - TOP_K).to(tl.int64)
            lid = tl.where(routed, lid, shared_lid)
            w = tl.load(w_ptr + row * TOP_K + col, mask=mask & routed, other=0.0)
            w = tl.where(routed, w, tl.where(pad, 0.0, shared_weight))
            tl.store(out_w_ptr + offs, w, mask=mask)
        phys = lid
        if MAP:
            phys = _eplb_map_ids(
                lid,
                row,
                mask,
                dispatch_ptr,
                l2p_ptr,
                cnt_ptr,
                num_logical,
                id_delta,
                R,
                dp_size,
                dp_rank,
            )
        tl.store(out_ids_ptr + offs, phys, mask=mask)
        if RECORD:
            # Off once EPLB is frozen (`set_recording`): map only.
            record_on = tl.load(record_on_ptr)
            if record_on != 0:
                # Histogram-aggregated: one atomic per distinct slot a block
                # saw. Out-of-range / masked-off lanes go to the sentinel bin
                # (== num_physical), which the store below never touches.
                in_range = mask & (phys >= 0) & (phys < num_physical)
                bin_idx = tl.where(in_range, phys, num_physical).to(tl.int32)
                hist = tl.histogram(bin_idx, NUM_BINS)
                bins = tl.arange(0, NUM_BINS)
                tl.atomic_add(load_ptr + bins, hist, mask=bins < num_physical)


def eplb_map_and_record_fused(
    layer: Any, topk_ids: torch.Tensor, gathered: bool = False
) -> torch.Tensor:
    """Fused logical->physical remap + expert-load record (one Triton launch).

    Drop-in replacement for the sequence
        topk_physical = eplb_map_logical_to_physical(layer, topk_logical)
        record_eplb_expert_load(layer, topk_physical)
    Returns topk_ids unchanged when EPLB metadata is unavailable (non-EP /
    pre-rebalance). Falls back to the original two-function path if Triton is
    unavailable. `gathered`: see `_replica_spread`.
    """
    return _eplb_route(layer, None, topk_ids, gathered=gathered)[1]


def eplb_append_shared_map_and_record_fused(
    layer: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_shared: int,
    shared_base: int,
    shared_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """`eplb_map_and_record_fused` with `num_shared` shared experts appended
    as routed ones -- logical ids `shared_base + s`, weight `shared_weight`;
    a pad row (routed to -1) takes none -- in the same launch. Returns the
    widened `(topk_weights, topk_ids)`."""
    return _eplb_route(
        layer, topk_weights, topk_ids, num_shared, shared_base, shared_weight
    )


def _append_shared_torch(topk_weights, topk_ids, num_shared, base, weight):
    """`_eplb_route_kernel`'s shared columns, for a build without Triton."""
    rows = topk_ids.shape[0]
    pad = topk_ids[:, :1] < 0
    shared_ids = torch.arange(base, base + num_shared, device=topk_ids.device)
    shared_ids = torch.where(pad, -1, shared_ids.to(topk_ids.dtype))
    shared_w = torch.where(pad, 0.0, weight).to(topk_weights.dtype)
    return (
        torch.cat((topk_weights, shared_w.expand(rows, num_shared)), dim=1),
        torch.cat((topk_ids, shared_ids.expand(rows, num_shared)), dim=1),
    )


@dataclass(frozen=True)
class EplbRouteTables:
    """What the route kernels read for a layer EPLB places: fixed-address
    views into the live metadata (a rebalance commits them in place), so
    cudagraph-safe."""

    dispatch: torch.Tensor  # [num_logical] this rank's local physical, or -1
    l2p: torch.Tensor  # [num_logical, num_replicas] replicas (-1 padded)
    cnt: torch.Tensor  # [num_logical] replica count
    load: torch.Tensor | None  # [num_physical] pass load counts, None: no record
    num_logical: int
    id_delta: int
    num_physical: int
    num_replicas: int
    # [1] int32 the kernels read before they record (`ExpertLoadMonitor.
    # set_recording`): part of the record, set whenever `load` is (the
    # monitor allocates both at once), None only with it.
    record_on: torch.Tensor | None


def eplb_places(layer: Any) -> bool:
    """Whether EPLB places `layer` (`_PLACED_LAYERS`): a membership test that
    builds nothing, for a route to ask before its other per-step checks and
    read `eplb_route_tables` only for a call it takes."""
    return layer in _PLACED_LAYERS


def eplb_records(layer: Any) -> bool:
    """Whether a route of `layer` records its load this step: its placement
    has a record buffer for it and the monitor is recording. Host state, read
    without building the tables, so a route can decline a wide step it would
    record before it builds them."""
    placement = _PLACED_LAYERS.get(layer)
    return (
        placement is not None
        and placement.monitor.recording
        and _record_buffer(placement, layer.layer_id) is not None
    )


def _record_buffer(placement: ExpertPlacement, layer_id: int) -> torch.Tensor | None:
    """The load row a route of `layer_id` records into (the placement window's
    `pass_count_buffer`), or None: no record."""
    return placement.monitor.pass_count_buffer(
        layer_id, int(placement.meta.num_physical_experts)
    )


def eplb_route_tables(layer: Any, device: torch.device) -> EplbRouteTables | None:
    """The tables `layer`'s routes are placed and recorded with: those of
    the placement EPLB places it by (`_PLACED_LAYERS`), or None where it
    places none (no remap, no record)."""
    placement = _PLACED_LAYERS.get(layer)
    if placement is None:
        return None
    return _route_tables(placement, layer.layer_id, device)


def _route_tables(
    placement: ExpertPlacement, layer_id: int, device: torch.device
) -> EplbRouteTables:
    meta = placement.meta
    dispatch = meta.logical_to_rank_dispatch_physical_map[layer_id]
    # Full replica table + counts feed the forced-remote token-spread path
    # (dispatch[e] == -1 -> pick a replica per token).
    l2p = meta.logical_to_physical_map[layer_id]
    cnt = meta.logical_replica_count[layer_id]
    if dispatch.device != device:
        dispatch = dispatch.to(device)
    if l2p.device != device:
        l2p = l2p.to(device)
    if cnt.device != device:
        cnt = cnt.to(device)
    num_logical = int(dispatch.numel())
    num_physical = int(meta.num_physical_experts)
    # Record buffer (== the placement window's _cur_pass_count[layer_id]);
    # None disables it. The placement is fixed for the server's lifetime, so
    # RECORD is a compile-time constexpr -> cudagraph capture fixes it, no
    # per-step host branch; the device flag `record_on` tracks both consumers.
    monitor = placement.monitor
    load = _record_buffer(placement, layer_id)
    record_on = monitor.record_flag() if load is not None else None
    return EplbRouteTables(
        dispatch=dispatch,
        l2p=l2p,
        cnt=cnt,
        load=load,
        num_logical=num_logical,
        id_delta=num_physical - num_logical,
        num_physical=num_physical,
        num_replicas=int(l2p.shape[-1]),
        record_on=record_on,
    )


def _eplb_route(
    layer: Any,
    topk_weights: torch.Tensor | None,
    topk_ids: torch.Tensor,
    num_shared: int = 0,
    shared_base: int = 0,
    shared_weight: float = 0.0,
    gathered: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    # One lookup resolves the layer's placement (`_PLACED_LAYERS`, bound at
    # EPLB init); EPLB off or the layer unplaced: nothing to do.
    placement = _PLACED_LAYERS.get(layer)
    if placement is None and num_shared == 0:
        return topk_weights, topk_ids
    owned = placement is not None

    if not _EPLB_HAS_TRITON:
        if num_shared:
            topk_weights, topk_ids = _append_shared_torch(
                topk_weights, topk_ids, num_shared, shared_base, shared_weight
            )
        if owned:
            topk_ids = eplb_map_logical_to_physical(layer, topk_ids, gathered)
            record_eplb_expert_load(layer, topk_ids)
        return topk_weights, topk_ids

    top_k = int(topk_ids.shape[-1])
    width = top_k + num_shared
    out_shape = (*topk_ids.shape[:-1], width)
    out_ids = topk_ids.new_empty(out_shape)
    out_w = topk_weights.new_empty(out_shape) if num_shared else topk_weights
    numel = out_ids.numel()
    if numel == 0:
        return out_w, out_ids

    tables = (
        _route_tables(placement, layer.layer_id, topk_ids.device) if owned else None
    )
    dispatch = l2p = cnt = load_buf = record_on = None
    num_logical = id_delta = num_physical = num_replicas = 0
    if tables is not None:
        dispatch, l2p, cnt, load_buf, record_on = (
            tables.dispatch,
            tables.l2p,
            tables.cnt,
            tables.load,
            tables.record_on,
        )
        num_logical, id_delta = tables.num_logical, tables.id_delta
        num_physical, num_replicas = tables.num_physical, tables.num_replicas
    record = load_buf is not None

    def grid(meta_kw):
        return (triton.cdiv(numel, meta_kw["BLOCK"]),)

    _eplb_route_kernel[grid](
        topk_ids.contiguous(),
        topk_weights.contiguous() if num_shared else None,
        out_ids,
        out_w if num_shared else None,
        dispatch,
        l2p,
        cnt,
        load_buf,
        num_logical,
        id_delta,
        num_physical,
        num_replicas,
        numel,
        shared_base,
        shared_weight,
        *_replica_spread(gathered),
        record_on,
        BLOCK=256,
        TOP_K=top_k,
        NUM_SHARED=num_shared,
        MAP=owned,
        RECORD=record,
        # next_pow2(num_physical + 1): the last bins hold out-of-range lanes.
        NUM_BINS=1 << num_physical.bit_length() if record else 1,
    )
    return out_w, out_ids
