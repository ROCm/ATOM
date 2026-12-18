"""EPLB module-A runtime helpers (statistics only)."""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import nullcontext, suppress
from dataclasses import dataclass
from datetime import timedelta
from functools import partial, wraps
from typing import Any

import torch
from aiter.dist.parallel_state import get_tp_group

from atom.config import get_current_atom_config
from atom.distributed.group_agreement import group_max
from atom.model_ops.eplb_comm import (
    AsyncEplbWorker,
    EplbCommunicator,
    PendingLayerCommit,
    _cpu_barrier,
    _sync_stream,
    create_eplb_communicator,
)
from atom.model_ops.eplb_policy import (
    PlacementPlan,
    PlacementPolicy,
    PlanContext,
    physical_load_to_logical_load,
)
from atom.model_ops.eplb_swap import SwapPolicy
from atom.utils import envs
from atom.utils.forward_context import get_forward_context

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
) -> torch.Tensor:
    """Build padded logical_to_physical map from p2l + rank + logcnt."""
    num_layers, num_physical = physical_to_logical.shape
    assert (
        physical_rank.shape == physical_to_logical.shape
    ), "physical_rank shape must match physical_to_logical"
    _, num_logical = logcnt.shape
    cur = int(logcnt.max().item())
    p2l_rows = physical_to_logical.cpu().tolist()
    prank_rows = physical_rank.cpu().tolist()
    logcnt_rows = logcnt.cpu().tolist()
    out_rows: list[list[list[int]]] = []
    for layer in range(num_layers):
        p2l_l = p2l_rows[layer]
        prank_l = prank_rows[layer]
        cnt_l = logcnt_rows[layer]
        row = [[-1] * cur for _ in range(num_logical)]
        for p in range(num_physical):
            e = p2l_l[p]
            rank = prank_l[p]
            assert 0 <= rank < cnt_l[e], "physical rank out of logical expert range"
            assert row[e][rank] == -1, "duplicate physical rank for logical expert"
            row[e][rank] = p
        for e in range(num_logical):
            need = cnt_l[e]
            if need == 0:
                continue
            got = sum(1 for r in range(need) if row[e][r] >= 0)
            assert got == need, "logical expert has missing physical ranks"
        out_rows.append(row)
    return torch.tensor(out_rows, dtype=torch.int32, device=physical_to_logical.device)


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


def make_placement_policy(name: str | None) -> PlacementPolicy:
    """The `PlacementPolicy` named by `EPLBConfig.placement_policy`."""
    if name == "swap":
        return SwapPolicy()
    return RebalancePolicy(resolve_placement_policy(name))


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
        l2p = _build_logical_to_physical_map(p2l, phyrank, logcnt)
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

    l2p = _build_logical_to_physical_map(p2l, phyrank, logcnt)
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


def _effective_p2p_chunk_size(*, requested: int, num_logical_experts: int) -> int:
    if num_logical_experts <= 1:
        return 1
    req = max(1, int(requested))
    max_allowed = num_logical_experts - 1
    if req > max_allowed:
        logger.warning(
            "EPLB ROCm P2P chunk size clamped from %d to %d "
            "(must be < num_logical_experts=%d).",
            req,
            max_allowed,
            num_logical_experts,
        )
        return max_allowed
    return req


def _as_p2p_bytes(t: torch.Tensor) -> torch.Tensor:
    """Reinterpret a tensor as uint8 for NCCL/RCCL P2P.

    NCCL/RCCL send/recv rejects packed low-bit dtypes (e.g. float4_e2m1fn_x2)
    and some fp8 dtypes. Weight migration is a raw byte copy, so a uint8 view is
    dtype-agnostic and correct. Both send and recv apply this, so element counts
    stay matched. The slice must be contiguous (true for empty_like temp buffers
    and contiguous expert-weight rows) so the uint8 view aliases the same storage
    — required for irecv to write into the real buffer rather than a copy.
    """
    if t.dtype == torch.uint8:
        return t
    if not t.is_contiguous():
        t = t.contiguous()
    return t.view(torch.uint8)


def _execute_batched_p2p_ops(
    *,
    ops_by_logical: dict[int, list[Any]],
    num_logical_experts: int,
    p2p_batch_chunk_size: int,
    cuda_stream: torch.cuda.Stream | None = None,
) -> None:
    total_ops = sum(len(v) for v in ops_by_logical.values())
    if total_ops == 0:
        return
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        raise RuntimeError(
            "torch.distributed must be initialized for EPLB migration P2P"
        )

    chunk = _effective_p2p_chunk_size(
        requested=p2p_batch_chunk_size, num_logical_experts=num_logical_experts
    )

    stream_ctx = (
        torch.cuda.stream(cuda_stream) if cuda_stream is not None else nullcontext()
    )
    with stream_ctx:
        for start in range(0, num_logical_experts, chunk):
            end = min(start + chunk, num_logical_experts)
            batch = []
            for logical_id in range(start, end):
                batch.extend(ops_by_logical.get(logical_id, []))
            if not batch:
                continue
            reqs = torch.distributed.batch_isend_irecv(batch)
            for req in reqs:
                req.wait()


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


def _migrate_single_layer(
    routed_experts_weights: list[torch.Tensor],
    temp_buffers: list[torch.Tensor],
    old_p2l_layer: torch.Tensor,
    new_p2l_layer: torch.Tensor,
    num_local_physical_experts: int,
    num_gpu_per_node: int,
    rank: int,
    world_size: int,
    ep_group: Any,
    num_logical_experts: int,
    p2p_batch_chunk_size: int = 32,
    cuda_stream: torch.cuda.Stream | None = None,
    communicator: EplbCommunicator | None = None,
) -> BufferCopyPlan:
    """Migrate one layer into temp buffers and return BufferCopyPlan for module-E."""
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
    with stream_ctx:
        for action in local_copy_actions:
            for w, b in zip(routed_experts_weights, temp_buffers):
                b[action.dst_slot].copy_(w[action.src_slot])

    if communicator is not None:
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
        communicator.set_transfer_context(recv_rows_by_rank=recv_rows_by_rank)
        for action in send_actions:
            communicator.add_send(
                [w[action.local_slot] for w in routed_experts_weights],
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

    # Legacy RCCL P2P path (case-4/5).
    ops_by_logical: dict[int, list[Any]] = {}
    for action in send_actions:
        for w in routed_experts_weights:
            op = torch.distributed.P2POp(
                torch.distributed.isend,
                _as_p2p_bytes(w[action.local_slot]),
                action.peer_rank,
                ep_group,
            )
            ops_by_logical.setdefault(action.logical_expert_id, []).append(op)
    for action in recv_actions:
        for b in temp_buffers:
            op = torch.distributed.P2POp(
                torch.distributed.irecv,
                _as_p2p_bytes(b[action.local_slot]),
                action.peer_rank,
                ep_group,
            )
            ops_by_logical.setdefault(action.logical_expert_id, []).append(op)

    _execute_batched_p2p_ops(
        ops_by_logical=ops_by_logical,
        num_logical_experts=num_logical_experts,
        p2p_batch_chunk_size=p2p_batch_chunk_size,
        cuda_stream=cuda_stream,
    )
    return buffer_copy_plan


def migrate_experts_chunk(
    layer_ids: list[int],
    old_meta: Any,
    new_meta: Any,
    expert_weights_of_layer: dict[int, list[torch.Tensor]],
    temp_buffers: list[torch.Tensor],
    ep_group: Any,
    nnodes: int,
    rank: int,
    p2p_batch_chunk_size: int | None = None,
    cuda_stream: torch.cuda.Stream | None = None,
    communicator: EplbCommunicator | None = None,
) -> dict[int, BufferCopyPlan]:
    """Chunk-level D entrypoint: fill temp buffers and return per-layer plans."""
    assert nnodes > 0
    if p2p_batch_chunk_size is None:
        cfg = get_current_atom_config()
        p2p_batch_chunk_size = int(getattr(cfg.eplb_config, "p2p_batch_chunk_size", 32))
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
        migrate_kwargs: dict[str, Any] = {
            "routed_experts_weights": routed_weights,
            "temp_buffers": temp_buffers,
            "old_p2l_layer": old_p2l_layer,
            "new_p2l_layer": new_p2l_layer,
            "num_local_physical_experts": num_local_physical,
            "num_gpu_per_node": num_gpu_per_node,
            "rank": rank,
            "world_size": world_size,
            "ep_group": ep_group,
            "num_logical_experts": num_logical_experts,
            "p2p_batch_chunk_size": p2p_batch_chunk_size,
            "cuda_stream": cuda_stream,
        }
        if communicator is not None:
            migrate_kwargs["communicator"] = communicator
        plans[layer_id] = _migrate_single_layer(**migrate_kwargs)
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
    with stream_ctx:
        for src_start, dst_start, length in runs:
            src_end = src_start + length
            dst_end = dst_start + length
            for b, w in zip(temp_buffers, expert_weights):
                # Keep fixed tensor addresses for cudagraph compatibility.
                w[dst_start:dst_end].copy_(b[src_start:src_end])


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
        if check_expert_map:
            live_meta.update(new_meta, [layer_id])
        else:
            live_meta.update(new_meta, [layer_id], check_expert_map=False)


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
    ep_group: Any,
    nnodes: int,
    rank: int,
    live_meta: Any,
    p2p_batch_chunk_size: int | None = None,
    cuda_stream: torch.cuda.Stream | None = None,
    communicator: EplbCommunicator | None = None,
) -> None:
    """Explicit upper-layer orchestration: per-layer D migrate -> E commit.

    temp_buffers are sized for one layer and intentionally reused.  Do not
    migrate the whole chunk before committing, or earlier layers would read the
    last migrated layer's staged data.
    """
    for layer_id in layer_ids:
        migrate_kwargs: dict[str, Any] = {
            "layer_ids": [layer_id],
            "old_meta": old_meta,
            "new_meta": new_meta,
            "expert_weights_of_layer": expert_weights_of_layer,
            "temp_buffers": temp_buffers,
            "ep_group": ep_group,
            "nnodes": nnodes,
            "rank": rank,
            "p2p_batch_chunk_size": p2p_batch_chunk_size,
            "cuda_stream": cuda_stream,
        }
        if communicator is not None:
            migrate_kwargs["communicator"] = communicator
        plans = migrate_experts_chunk(**migrate_kwargs)
        commit_experts_chunk(
            layer_ids=[layer_id],
            plans=plans,
            temp_buffers=temp_buffers,
            expert_weights_of_layer=expert_weights_of_layer,
            live_meta=live_meta,
            new_meta=new_meta,
            cuda_stream=cuda_stream,
        )


def count_physical_load(topk_physical: torch.Tensor, num_physical: int) -> torch.Tensor:
    """Count per-physical expert load for one pass.

    Invalid ids (`<0` or `>= num_physical`) are ignored.

    Capture-safe: uses only fixed-shape elementwise ops + scatter_add_, so it
    can run inside a hip/cuda graph capture (decode path). Avoids torch.bincount,
    boolean-mask indexing, and `.any()` host-syncs -- all of which raise
    "operation not permitted when stream is capturing".
    """
    assert topk_physical.dtype in (
        torch.int32,
        torch.int64,
    ), f"topk_physical must be int32 or int64, got {topk_physical.dtype}"
    counts = torch.zeros(num_physical, dtype=torch.int32, device=topk_physical.device)
    # numel() reads static shape metadata (a host int), safe during capture.
    if topk_physical.numel() == 0:
        return counts

    flat = topk_physical.reshape(-1).to(torch.int64)
    valid = (flat >= 0) & (flat < num_physical)
    # Route invalid ids to slot 0 but contribute 0 so they don't affect counts.
    safe_idx = torch.where(valid, flat, torch.zeros_like(flat))
    contrib = valid.to(torch.int32)
    counts.scatter_add_(0, safe_idx, contrib)
    return counts


class ExpertLoadMonitor:
    def __init__(self, *, enabled: bool, window_size: int):
        self.enabled = enabled
        self.window_size = max(1, int(window_size))
        self._slot = 0
        self._filled = 0
        self._num_layers = 0
        self._num_physical = 0
        self._device: torch.device | None = None
        self._cur_pass_count: torch.Tensor | None = None
        self._expert_load_window: torch.Tensor | None = None
        self._logged_first_record: bool = False
        self._logged_logical_without_metadata: bool = False
        self._load_group: Any | None = None
        self._load_cpu_group: Any | None = None
        # ATOM_EPLB_DECODE_STATS: commit every real pass that ran tokens,
        # decode included, not only pure-prefill ones.
        self.count_all_steps: bool = bool(envs.ATOM_EPLB_DECODE_STATS)
        # Draft models (DSpark, Eagle MTP steps i >= 1) execute with
        # context.is_prefill=False even inside pure-prefill steps; keep RECORD
        # enabled on draft monitors so draft load is always captured.
        self.always_record_passes: bool = False
        # Set when TR_HYBRID token graphs are active so capture_cudagraph()'s
        # decode warmup pass (in_hipgraph=True, tr_graph=None) compiles the same
        # RECORD=True kernel that the following tr_graph=="record" pass captures.
        self.tr_hybrid_capture: bool = False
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

        self._cur_pass_count = torch.zeros(
            (num_layers, num_physical), dtype=torch.int32, device=device
        )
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

    def should_record_current_pass(self) -> bool:
        """Return True iff the current forward pass's expert counts are needed.

        When neither ``ATOM_EPLB_DECODE_STATS`` (``count_all_steps``) nor a
        ``_pass_observer`` (e.g. ``SwapPolicy``) is active, ``on_forward_end``
        discards decode counts anyway — so skipping ``RECORD`` on non-shared
        decode forwards avoids per-layer ``tl.histogram`` + ``tl.atomic_add``
        work. During ``TokenGraph`` recording (``tr_graph == "record"``) and
        its preceding ``TR_HYBRID`` warmup pass (``tr_hybrid_capture`` with
        ``in_hipgraph=True``), recording stays enabled so
        ``@token_graph(per_phase=False)`` buckets capture ``RECORD=True`` and
        compile that specialization during warmup rather than inside
        ``hipStreamBeginCapture``. Draft monitors set ``always_record_passes``
        so DSpark and Eagle MTP ``i >= 1`` passes (which run with
        ``is_prefill=False`` even during pure-prefill steps) always record.
        """
        if not self.enabled or self._cur_pass_count is None:
            return False
        if (
            self.count_all_steps
            or self.always_record_passes
            or self._pass_observer is not None
        ):
            return True
        fwd_ctx = get_forward_context()
        if fwd_ctx.tr_graph == "record":
            return True
        ctx = fwd_ctx.context
        if ctx is None or ctx.is_prefill:
            return True
        return bool(self.tr_hybrid_capture and fwd_ctx.in_hipgraph)

    def on_forward_start(self) -> None:
        if not self.enabled or self._cur_pass_count is None:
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
        if recording is disabled / uninitialized / out of capacity. Lets the
        fused EPLB map+record kernel atomic_add straight into the live buffer
        (same target as record())."""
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
        if not self.enabled or layer_id < 0:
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
                # Non-RCCL EPLB communicators reduce the small [layers, physical]
                # int64 load table over their eager Gloo CPU group so serving
                # never touches RCCL or triggers a lazy ncclCommInitRank stall
                # on the first rebalance gate.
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


# Bounded Gloo timeout for the async worker CPU process group so a crashed or
# failed peer rank never parks healthy workers indefinitely in peer barriers.
_EPLB_WORKER_CPU_GROUP_TIMEOUT = timedelta(seconds=30)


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
        self.weights: dict[int, list[torch.Tensor]] = {}
        # One layer's temp buffers, reused by every layer and rebalance.
        self.temp: list[torch.Tensor] | None = None
        # 1 slot for sync; 2-slot ping-pong ring buffer for async mode.
        self.temp_slots: list[list[torch.Tensor]] = []
        # Non-RCCL MoRI communicator sized to this placement's layer slab.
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
    ):
        self.enabled = enabled
        self.rebalance_interval = int(rebalance_interval)
        self.rebalance_min_balancedness = float(rebalance_min_balancedness)
        self.rebalance_balancedness_agg = str(rebalance_balancedness_agg).lower()
        self.placement_policy = str(placement_policy).lower().strip()
        self.communicator_name = str(communicator).lower().strip()
        if not isinstance(use_async, bool):
            raise TypeError(f"EPLB use_async must be bool, got {use_async!r}")
        self.use_async = use_async
        assert not (self.use_async and self.communicator_name == "rccl"), (
            "EPLB use_async=True requires a non-RCCL communicator "
            "('symm_mem', 'mori_cco', 'mori_io_fabric', or 'mori_io_rdma')"
        )
        # The target model's placed layers; with ``include_draft_layers`` the
        # drafter's are a second placement (`_draft_placement`). Every one is
        # driven the same way: arm, reset, restore, the forward hooks, the
        # start placement and the schedule.
        self.target = ExpertPlacement(
            monitor, make_placement_policy(self.placement_policy)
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
        # Dedicated process group for EPLB weight-migration P2P, isolated from the
        # EP group that the forward pass (MoE all-to-all etc.) runs on. NCCL/RCCL
        # matches P2P per (peer, per-communicator op order); if migration isend/
        # irecv shared the EP communicator with in-flight forward P2P/collectives,
        # a migration send could cross-match a forward op to the same peer and hang.
        # SGLang avoids this by issuing migration P2P on a separate (default) group;
        # we mirror that with an EP-membership subgroup used only for migration.
        self._migration_group: Any | None = None
        # Dedicated Gloo CPU groups & MoRI communicator for symm_mem / RDMA /
        # async EPLB (zero RCCL involvement when communicator_name != "rccl").
        self._eplb_worker_cpu_group: Any | None = None
        self._eplb_main_cpu_group: Any | None = None
        self._async_worker: AsyncEplbWorker | None = None
        self._async_announced_layers: list[int] | None = None
        self._async_active_placement: ExpertPlacement | None = None
        self._async_rebalance_stats: dict[str, Any] | None = None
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
        if self.communicator_name == "rccl":
            # Pre-allocate ONE layer's temp buffers, reused across every layer
            # and every rebalance. Allocating per-layer per-rebalance under a
            # loaded server (KV budget full) spikes memory and OOMs. Reserved
            # here — before KV-cache sizing (model_runner initializes EPLB
            # first) — so the KV budget accounts for it. Non-RCCL MoRI backends
            # adopt their own symmetric/RDMA buffers in _maybe_initialize_runtime.
            p.temp = [torch.empty_like(w) for w in p.weights[min(layers)]]
            p.temp_slots = [p.temp]
        # Guard the trivial placement against the checkpoint loader BEFORE
        # _bind_layer_expert_maps overwrites layer.expert_map with our copy.
        self._assert_placement_matches_loaded(p)
        self._bind_layer_expert_maps(p)

    def _draft_placement(self, owner: Any, ep: Any) -> ExpertPlacement | None:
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
        monitor.always_record_passes = True
        monitor.tr_hybrid_capture = self.monitor.tr_hybrid_capture
        monitor.set_load_group(ep, cpu_group=self._eplb_main_cpu_group)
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
        self._place(self.target, layers)

        try:
            from aiter.dist.parallel_state import get_ep_group

            ep = get_ep_group()
            self.monitor.set_load_group(ep)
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

        if self.communicator_name == "rccl":
            # Dedicated communicator for migration P2P (same members/order as the
            # EP group, so the ep-relative peer ranks in the migration plan stay
            # valid). Isolating migration off the EP communicator prevents its
            # isend/irecv from cross-matching in-flight forward ops on that group.
            # new_group is collective over the default group; every rank calls it.
            self._migration_group = torch.distributed.new_group(ranks=ep_global_ranks)
        else:
            # Non-RCCL MoRI backend: create a Gloo CPU group (standard/multinode
            # timeout) for startup probing, load reduction, and main-thread
            # lockstep commit consensus. Only create a second isolated Gloo group
            # with a bounded timeout when use_async=True so a failed peer never
            # parks healthy workers indefinitely in a runtime peer barrier.
            self._eplb_main_cpu_group = torch.distributed.new_group(
                ranks=ep_global_ranks, backend="gloo"
            )
            if self.use_async:
                self._eplb_worker_cpu_group = torch.distributed.new_group(
                    ranks=ep_global_ranks,
                    backend="gloo",
                    timeout=_EPLB_WORKER_CPU_GROUP_TIMEOUT,
                )
            else:
                self._eplb_worker_cpu_group = self._eplb_main_cpu_group
            self.monitor.set_load_group(ep, cpu_group=self._eplb_main_cpu_group)
            self._migration_group = None
        self._check_decode_stats_group(len(ep_global_ranks))

        draft = self._draft_placement(owner, ep)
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

        # Pre-allocate staging temp buffers (1 slot for sync; 2-slot ping-pong
        # ring buffer for async to overlap background layer i+1 transfer with
        # main-thread layer i commit), or adopt the buffer slots owned by
        # MoRIIO FABRIC / MoRIIO RDMA / MoRI CCO so we do not double-allocate.
        num_recv_buffers = 2 if self.use_async else 1
        if self.communicator_name != "rccl":
            try:
                for p in self.placements:
                    assert p.meta is not None
                    first_id = min(p.layers)
                    p.communicator = create_eplb_communicator(
                        backend=self.communicator_name,
                        cpu_group=self._eplb_main_cpu_group,
                        runtime_cpu_group=self._eplb_worker_cpu_group,
                        rank=self._ep_rank,
                        world_size=p.meta.ep_size,
                        expert_weights_of_layer=p.weights,
                        num_buffers=num_recv_buffers,
                    )
                    assert p.communicator is not None
                    if p.communicator.owned_expert_buffers is not None:
                        p.temp_slots = p.communicator.owned_expert_buffers
                    else:
                        p.temp_slots = [
                            [torch.empty_like(w) for w in p.weights[first_id]]
                            for _ in range(num_recv_buffers)
                        ]
                    p.temp = p.temp_slots[0]
            except BaseException:
                self.close()
                raise

        try:
            cfg = get_current_atom_config().eplb_config
            self._rebalance_layers_per_chunk = int(
                getattr(cfg, "rebalance_layers_per_chunk", 64)
            )
            self._p2p_batch_chunk_size = int(getattr(cfg, "p2p_batch_chunk_size", 32))
        except Exception:  # noqa: BLE001 - optional eplb_config, fall back to defaults
            self._rebalance_layers_per_chunk = 64
            self._p2p_batch_chunk_size = 32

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
            if self._migration_group is not None:
                # PyTorch requires all ranks to participate when batch_isend_irecv is
                # the first collective on an NCCL process group. Initialize the dedicated
                # migration group with an all-rank barrier because fill_redundant issues
                # asymmetric P2P operations involving only a subset of EP ranks.
                torch.distributed.barrier(group=self._migration_group)
            for p in self.placements:
                # The layers whose experts are elsewhere already are taken as they are.
                start = self._start_placement
                kept = self._adopt(start, placement=p) if start else set()
                self.fill_redundant(
                    [i for i in sorted(p.layers) if i not in kept], placement=p
                )
            # Start the async worker AFTER synchronous startup fill_redundant finishes.
            if self.use_async and self.target.communicator is not None:
                device = layers[min(layers)].w13_weight.device
                self._async_worker = AsyncEplbWorker(
                    device=device,
                    communicator=self.target.communicator,
                    worker_cpu_group=self._eplb_worker_cpu_group,
                )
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
        if p.communicator is not None:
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
                ep_group=self._migration_group,
                nnodes=self._nnodes,
                rank=self._ep_rank,
                live_meta=p.meta,
                p2p_batch_chunk_size=self._p2p_batch_chunk_size,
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
    def expert_weight_views(layer: Any, num_local: int) -> list[torch.Tensor]:
        """``layer``'s live expert weights, expert-major ``[num_local, ...]``
        views a migration copies slots of in place."""
        # Specialized quant methods own their live weight layout. Ask the method
        # for expert-major views so EPLB never needs to know Mega-private fields
        # or shuffle details. Methods without this hook use the legacy collector.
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
                return method_views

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
                per_expert = tensor.view(
                    ref_experts, d0 // ref_experts, *tensor.shape[1:]
                )
            else:
                # Not per-expert mappable (e.g. global/per-tensor scalar). Skip —
                # such tensors are not relocated with experts.
                continue
            if int(per_expert.shape[0]) >= num_local:
                tensors.append(per_expert[:num_local])
        return tensors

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
        # from migrate_and_commit_chunk immediately. Without a barrier they race
        # ahead into the warmup forward while the migrating ranks are still running
        # P2P. Barrier so all ranks finish migration before any proceeds.
        self._migration_barrier()
        logger.info(
            "EPLB fill_redundant: initialized %d redundant slots/layer across "
            "%d layers",
            m.num_physical_experts - m.num_logical_experts,
            len(layer_ids),
        )

    def _migration_barrier(self) -> None:
        if self._migration_group is not None:
            torch.distributed.barrier(group=self._migration_group)
        elif self._eplb_main_cpu_group is not None:
            _sync_stream(None)
            _cpu_barrier(self._eplb_main_cpu_group)

    def _emit_async_after(self) -> None:
        """Emit ``after(layers, current_rows, False)`` once for any open async
        move-listener announcement (normal completion, discard, error, close)."""
        layer_ids = self._async_announced_layers
        p = self._async_active_placement or self.target
        self._async_announced_layers = None
        self._async_active_placement = None
        if layer_ids is None:
            return
        if self._move_listeners and p.meta is not None:
            layers = {i: p.layers[i] for i in layer_ids if i in p.layers}
            p2l = p.meta.physical_to_logical_map
            rows = {i: p2l[i].tolist() for i in layers}
            for _, after in self._move_listeners:
                after(layers, rows, False)

    def _drain_async_discard(self) -> None:
        """Cancel and wait for any in-flight async rebalance to finish without
        applying its remaining staged layers (used before reset/restore)."""
        if self._async_worker is not None and (
            self._async_worker.in_progress or self._async_worker.error is not None
        ):
            try:
                self._async_worker.drain(
                    self._eplb_main_cpu_group, commit_fn=None, cancel=True
                )
            finally:
                self._async_rebalance_stats = None
                self._emit_async_after()

    def close(self, *, timeout: float | None = None) -> None:
        """Stop the background async EPLB worker, close the MoRI communicator(s),
        and finalize any open move-listener announcements.

        Waits for the worker thread to exit before tearing down any
        communicator (or returning to callers that destroy Gloo groups). If
        ``timeout`` expires while the worker is still alive, keeps the
        communicator(s) open and re-raises ``TimeoutError`` to avoid tearing
        down active handles under a running worker thread.
        """
        worker = self._async_worker
        if worker is not None:
            try:
                worker.close(timeout=timeout)
            except BaseException:
                if worker.is_alive:
                    raise
                self._async_rebalance_stats = None
                self._emit_async_after()
                logger.exception("AsyncEplbWorker.close() raised after thread exit")
            self._async_worker = None
        self._async_rebalance_stats = None
        self._emit_async_after()
        for p in self.placements:
            # Drop tensor views before freeing the backing VMM/fabric slabs.
            p.temp_slots = []
            p.temp = None
            comm = p.communicator
            p.communicator = None
            if comm is not None:
                with suppress(Exception):
                    comm.close()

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
        statistics, which the policy reads through its placement now live."""
        for p in self.placements:
            p.monitor.reset()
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
            self._migration_barrier()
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

        # Poll & commit any ready layer from the background async worker in
        # lockstep across all EP ranks (runs on every forward step regardless of
        # prefill/decode so an in-flight rebalance drains rapidly).
        if self._async_worker is not None and (
            self._async_worker.in_progress or self._async_worker.error is not None
        ):
            try:
                self._async_worker.try_consume_ready(
                    self._eplb_main_cpu_group, self._commit_async_layer
                )
            except BaseException:
                self._async_rebalance_stats = None
                self._emit_async_after()
                raise
            if self._async_worker.in_progress:
                return

        if self.decode_stats:
            self._decode_step(dp_group_tokens)
            return

        # Resolve a migration-group-uniform has-prefill flag.
        if self._dp_is_migration_group and dp_any_has_prefill is not None:
            # DP group == migration group: reuse the DP sync's has-prefill OR for
            # free (no extra collective).
            has_prefill = dp_any_has_prefill
        elif self._eplb_main_cpu_group is not None:
            # Non-RCCL backend: OR on the CPU Gloo group (zero RCCL / CUDA sync).
            has_prefill = bool(
                group_max(1 if local_has_prefill else 0, self._eplb_main_cpu_group)
            )
        else:
            # OR the local has-prefill flag over exactly the migration collective
            # (the group the rebalance actually runs on).
            flag = torch.tensor(
                [1 if local_has_prefill else 0], device="cuda", dtype=torch.int32
            )
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MAX, group=self._migration_group
            )
            has_prefill = bool(flag.item())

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
            if self._async_worker is not None and (
                self._async_worker.in_progress or self._async_worker.error is not None
            ):
                try:
                    self._async_worker.drain(
                        self._eplb_main_cpu_group, self._commit_async_layer
                    )
                except BaseException:
                    self._async_rebalance_stats = None
                    self._emit_async_after()
                    raise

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
        statistics are read no more, and the whole schedule stops unless
        another placement still needs points."""
        p.stop_reason = reason
        p.policy.stop(p.monitor)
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

    def _commit_async_layer(self, pending: PendingLayerCommit) -> None:
        """Main-thread lockstep commit for one background-transferred layer."""
        p = self._async_active_placement or self.target
        assert p.meta is not None
        slot_buf = p.temp_slots[pending.buffer_slot] if p.temp_slots else p.temp
        assert slot_buf is not None
        layer_id = pending.layer_id
        t0 = time.perf_counter()
        p.policy.before_layers_commit([layer_id])
        commit_layer(
            plan=pending.copy_plan,
            temp_buffers=slot_buf,
            expert_weights=p.weights[layer_id],
            live_meta=p.meta,
            new_meta=pending.new_meta,
            layer_id=layer_id,
            cuda_stream=None,
            check_expert_map=False,
        )
        commit_ms = (time.perf_counter() - t0) * 1e3
        self._committed(layer_id)
        stats = self._async_rebalance_stats
        if stats is not None:
            stats["commit_ms"].append(commit_ms)
            stats["moved_slots"] += len(pending.copy_plan)
            if pending.is_last:
                t_list = stats["transfer_ms"]
                c_list = stats["commit_ms"]
                wall_ms = (time.perf_counter() - stats["t_start"]) * 1e3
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
                    max(t_list) if t_list else 0.0,
                    sum(c_list) / max(len(c_list), 1),
                    max(c_list) if c_list else 0.0,
                    wall_ms,
                )
                self._async_rebalance_stats = None
        if pending.is_last:
            self._emit_async_after()

    def _async_transfer_one(
        self,
        p: ExpertPlacement,
        p_comm: EplbCommunicator,
        new_snapshot: Any,
        stats: dict[str, Any],
        layer_id: int,
        old_m: Any,
        _new_m: Any,
        bg_stream: torch.cuda.Stream | None,
    ) -> BufferCopyPlan:
        t_tr0 = time.perf_counter()
        slot = p_comm.active_buffer_slot
        slot_buf = p.temp_slots[slot] if p.temp_slots else p.temp
        assert slot_buf is not None
        plans = migrate_experts_chunk(
            layer_ids=[layer_id],
            old_meta=old_m,
            new_meta=new_snapshot,
            expert_weights_of_layer=p.weights,
            temp_buffers=slot_buf,
            ep_group=None,
            nnodes=self._nnodes,
            rank=self._ep_rank,
            p2p_batch_chunk_size=self._p2p_batch_chunk_size,
            cuda_stream=bg_stream,
            communicator=p_comm,
        )
        stats["transfer_ms"].append((time.perf_counter() - t_tr0) * 1e3)
        return plans[layer_id]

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
        if self._async_worker is not None and p.communicator is not None:
            # Verify slot-ownership invariance once per async rebalance instead
            # of inside each per-layer commit_layer() call (which passes
            # check_expert_map=False to avoid a D2H torch.equal sync per layer).
            p.meta.assert_expert_map_unchanged(new_meta, layer_ids)
            logger.info(
                "EPLB %sasync rebalance #%d ep_rank=%d: rearrange=%.1fms; "
                "submitting %d layers to %s background worker",
                p.label,
                _rc,
                _ep_rank,
                rearrange_ms,
                len(layer_ids),
                self.communicator_name,
            )
            if self._move_listeners:
                layers = {i: p.layers[i] for i in layer_ids}
                for before, _ in self._move_listeners:
                    before(layers)
            self._async_active_placement = p
            self._async_announced_layers = list(layer_ids)
            try:
                # Snapshot both old and new p2l on CPU once on the main thread so:
                #  1) main-thread commits of earlier layers cannot mutate old_p2l
                #     while the background thread plans later layers; and
                #  2) the background thread never calls `.tolist()` on a CUDA
                #     tensor (which would issue a synchronous D2H copy on stream 0).
                old_snapshot = type(
                    "_MetaSnapshot",
                    (),
                    {
                        "physical_to_logical_map": (
                            p.meta.physical_to_logical_map.detach().cpu().clone()
                        ),
                        "num_logical_experts": int(p.meta.num_logical_experts),
                    },
                )()
                new_snapshot = type(
                    "_MetaSnapshot",
                    (),
                    {
                        "physical_to_logical_map": (
                            new_meta.physical_to_logical_map.detach().cpu().clone()
                        ),
                        "num_logical_experts": int(new_meta.num_logical_experts),
                    },
                )()

                stats: dict[str, Any] = {
                    "rebalance_id": _rc,
                    "t_start": time.perf_counter(),
                    "transfer_ms": [],
                    "commit_ms": [],
                    "moved_slots": 0,
                }
                self._async_rebalance_stats = stats
                p_comm = p.communicator
                transfer_fn = partial(
                    self._async_transfer_one, p, p_comm, new_snapshot, stats
                )
                self._async_worker.submit(
                    layer_ids=list(layer_ids),
                    old_meta=old_snapshot,
                    new_meta=new_meta,
                    transfer_fn=transfer_fn,
                    communicator=p_comm,
                )
            except BaseException:
                self._async_rebalance_stats = None
                self._emit_async_after()
                raise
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
            # at init) across every layer/rebalance — no serving-time alloc, no
            # OOM spike. Each layer's migrate+commit finishes before the next
            # reuses them. Same approach as vllm's shared weights_buffer.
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
        or _MANAGER.communicator_name != str(communicator).lower().strip()
        or _MANAGER.use_async != bool(use_async)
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
    cg_mode = cfg.compilation_config.cudagraph_mode
    monitor.tr_hybrid_capture = bool(
        not cfg.enforce_eager and cg_mode is not None and cg_mode.uses_tr_hybrid()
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
            # Histogram-aggregated: one atomic per distinct slot a block saw.
            # Out-of-range / masked-off lanes go to the sentinel bin
            # (== num_physical), which the store below never touches.
            in_range = mask & (phys >= 0) & (phys < num_physical)
            bin_idx = tl.where(in_range, phys, num_physical).to(tl.int32)
            hist = tl.histogram(bin_idx, NUM_BINS)
            bins = tl.arange(0, NUM_BINS)
            tl.atomic_add(
                load_ptr + bins, hist, mask=(bins < num_physical) & (hist > 0)
            )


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
    # None disables it. Skipping RECORD on decode (when neither decode_stats
    # nor a pass observer is active) bakes RECORD=False into decode graphs.
    load = (
        placement.monitor.pass_count_buffer(layer_id, num_physical)
        if placement.monitor.should_record_current_pass()
        else None
    )
    return EplbRouteTables(
        dispatch=dispatch,
        l2p=l2p,
        cnt=cnt,
        load=load,
        num_logical=num_logical,
        id_delta=num_physical - num_logical,
        num_physical=num_physical,
        num_replicas=int(l2p.shape[-1]),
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
    dispatch = l2p = cnt = load_buf = None
    num_logical = id_delta = num_physical = num_replicas = 0
    if tables is not None:
        dispatch, l2p, cnt, load_buf = (
            tables.dispatch,
            tables.l2p,
            tables.cnt,
            tables.load,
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
        BLOCK=256,
        TOP_K=top_k,
        NUM_SHARED=num_shared,
        MAP=owned,
        RECORD=record,
        # next_pow2(num_physical + 1): the last bins hold out-of-range lanes.
        NUM_BINS=1 << num_physical.bit_length() if record else 1,
    )
    return out_w, out_ids
