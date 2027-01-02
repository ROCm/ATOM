# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""The "node_swap" placement policy, and MoE layers whose experts an
extension's launch runs (`eplb.own_expert_launch`), CPU: a plan, the refusals,
and four ranks that serve while the experts move."""

import gc
import sys
import weakref
from datetime import timedelta
from functools import partial
from types import ModuleType, SimpleNamespace

import pytest
import torch
from aiter_stub import atom_without_aiter

from atom.config import EPLBConfig, use_custom_atom_config

with atom_without_aiter() as _load:
    eplb = _load("atom.model_ops.eplb")

NUM_RANKS, RANKS_PER_NODE, SLOTS = 4, 2, 6  # slots a rank
NUM_EXPERTS, TOP_K, HIDDEN = NUM_RANKS * SLOTS, 3, 8
# How many of the group's routes an expert takes in a step: 18 a rank, those of one
# rank of each node by six experts, those of the other by one.
PICKS = torch.tensor(([3] * SLOTS + [3 * SLOTS] + [0] * (SLOTS - 1)) * 2)
IDS = torch.arange(NUM_EXPERTS).repeat_interleave(PICKS).view(TOP_K, -1).T
ROWS, STEPS, LOAD_CHANGES_AT = len(IDS), 34, 15


class _Layer(torch.nn.Module):
    """A MoE layer without an all-to-all backend. An expert is two rows of whole
    numbers: every sum below is exact in FP32."""

    use_ep, gathers_dp_rows, num_redundant_experts = True, True, 0
    global_num_experts, top_k, ep_size = NUM_EXPERTS, TOP_K, NUM_RANKS
    moe_parallel_config = SimpleNamespace(local_ep_size=RANKS_PER_NODE)
    expert_layout = SimpleNamespace(shared_is_routed=False)

    def __init__(self, layer_id, ep_rank, tile_rows, device="cpu"):
        super().__init__()
        self.layer_id, self.ep_rank = layer_id, ep_rank
        self.full = torch.randint(-9, 9, (2, NUM_EXPERTS, HIDDEN)).float().to(device)
        mine = self.full.chunk(NUM_RANKS, dim=1)[ep_rank].clone()
        self.w13_weight, self.w2_weight = mine
        # Answers for a rank's rows a step alone: a route counted twice, or not
        # at all, asks for others.
        tiles = {(ROWS // NUM_RANKS, NUM_RANKS): tile_rows}
        self.quant_method = SimpleNamespace(
            places_experts=True,
            decode_m_tile=lambda rows, *, dp_size: tiles[rows, dp_size],
        )

    def run(self, slots, x, out):
        """This rank's part of every row's sum. Returns which routes it ran."""
        own = slots // SLOTS == self.ep_rank
        slot = torch.where(own, slots % SLOTS, 0)
        outputs = self.w13_weight[slot] * x[:, None] + self.w2_weight[slot]
        out.copy_((outputs * own[..., None]).sum(dim=1))
        return own

    def launch(self, tables, x, ids, out):
        """An extension's launch: the live tables put the group's rows on slots,
        and each rank counts the routes its own slots took."""
        slots = tables.l2p[:, 0][ids].long()
        own = self.run(slots, x, out) & tables.record_on.bool()
        tables.load.scatter_add_(0, slots.flatten(), own.flatten().int())


def _config(ranks_per_node=RANKS_PER_NODE, **eplb_config):
    return use_custom_atom_config(
        SimpleNamespace(
            eplb_enable=True,
            parallel_config=SimpleNamespace(data_parallel_size_local=ranks_per_node),
            eplb_config=EPLBConfig(**eplb_config),
        )
    )


@pytest.mark.parametrize(
    "tile_rows, nodes_alike, moved",
    [(32, True, 8), (8, True, 4), (3, True, 0), (None, True, 0), (32, False, 0)],
)
@pytest.mark.parametrize("num_shared", [0, 1])
def test_a_plan_evens_out_the_tiles_inside_each_node(
    tile_rows, nodes_alike, moved, num_shared
):
    """Six experts of three rows a step against one of 18: two swaps a node even
    out tiles of 32 rows, one swap tiles of 8. With tiles of 3 a swap would gain
    next to nothing, and the rows alone are even. Nor does an expert leave a node
    whose two ranks have six experts each for one whose ranks have one. A shared
    expert that is routed is one of a row's three routes."""
    picks = PICKS if nodes_alike else PICKS.view(2, 2, SLOTS).transpose(0, 1).flatten()
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1, num_logical_experts=NUM_EXPERTS, ep_size=NUM_RANKS, ep_rank=0
    )
    monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=4)
    monitor.set_load_group(SimpleNamespace(world_size=1))
    monitor.initialize_for_metadata(live)
    layers = {0: _Layer(0, 0, tile_rows)}
    layers[0].top_k = TOP_K - num_shared
    layers[0].expert_layout = SimpleNamespace(
        shared_is_routed=num_shared > 0, num_fused_shared_experts=num_shared
    )
    context = eplb.PlanContext(live, layers, num_nodes=1, dp_size=NUM_RANKS)
    policy = eplb.make_placement_policy("node_swap")
    assert policy.plan(monitor, context) is None  # no load yet
    home = torch.arange(NUM_EXPERTS)
    ids = home.repeat_interleave(picks)
    for _ in range(3):
        monitor.on_forward_start()
        monitor.record(layer_id=0, topk_physical=ids, num_physical=NUM_EXPERTS)
        monitor.on_forward_end(False)
    plan = policy.plan(monitor, context)
    assert (plan is not None) == (moved > 0)
    if moved:
        assert (plan.logical_to_physical[0, :, 0] != home).sum() == moved


@pytest.mark.parametrize(
    "key, value",
    [("num_physical", 56), ("dp_size", 1), ("local", 3), ("local", 1), ("stats", "0")],
)
def test_a_deployment_it_cannot_place_is_refused(monkeypatch, key, value):
    given = {"num_logical": 48, "num_physical": 48, "ep_size": 8, "dp_size": 8}
    given |= {"local": 4, "stats": "1", key: value}
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", given.pop("stats"))
    policy = eplb.make_placement_policy("node_swap")
    with _config(given.pop("local")), pytest.raises(RuntimeError, match="'node_swap'"):
        policy.check_deployment(**given)


def test_a_registered_layer_is_freed_with_its_model():
    layer = _Layer(0, 0, tile_rows=None)
    eplb.own_expert_launch(layer)
    gone = weakref.ref(layer)
    del layer
    gc.collect()
    assert gone() is None


def test_nodes_of_different_sizes_are_refused_on_every_rank():
    live = eplb.ExpertLocationMetadata.from_trivial(
        num_layers=1, num_logical_experts=8, ep_size=8, ep_rank=5
    )
    others = torch.tensor([2, 2, 2, 2, 4, 0, 4, 4])
    monitor = SimpleNamespace(all_reduce_counts=lambda mine: mine + others)
    policy = eplb.make_placement_policy("node_swap")
    with _config(4), pytest.raises(RuntimeError, match=r"\[2, 2, 2, 2, 4, 4, 4, 4\]"):
        policy.start(monitor, live)


@pytest.mark.parametrize("policy", ["naive", "biased", "swap"])
def test_another_policy_refuses_the_layers_of_an_own_launch(policy):
    layer = _Layer(1, 0, 32)
    eplb.own_expert_launch(layer)
    refused = pytest.raises(RuntimeError, match="'node_swap' places such layers")
    with _config(placement_policy=policy), refused:
        eplb.initialize_eplb_runtime(SimpleNamespace(model=layer))


def _serve(rank, device_type, tmp_path):
    on_gpu, dist = device_type == "cuda", torch.distributed
    device = torch.device(device_type, rank if on_gpu else None)
    if on_gpu:
        torch.cuda.set_device(device)
    # Ranks that plan a layer apart wait for each other: not for half an hour.
    dist.distributed_c10d.default_pg_timeout = timedelta(minutes=2)
    dist.init_process_group(
        "nccl" if on_gpu else "gloo",
        init_method=f"file://{tmp_path}/meet",
        rank=rank,
        world_size=NUM_RANKS,
    )
    groups = ModuleType("aiter.dist.parallel_state")
    groups.get_ep_group = groups.get_dp_group = lambda: SimpleNamespace(
        device_group=dist.group.WORLD, world_size=NUM_RANKS, rank_in_group=rank
    )
    sys.modules["aiter.dist.parallel_state"] = groups
    eplb._EPLB_HAS_TRITON = on_gpu
    torch.manual_seed(0)  # every rank makes the same experts and rows
    # Each rank has a tile of its own: left to themselves they would plan apart.
    layers = [_Layer(i, rank, [32, 8, 4, 2][rank], device) for i in (1, 2, 3)]
    for layer in layers:
        eplb.own_expert_launch(layer)
    with _config(
        placement_policy="node_swap",
        load_window_size=4,
        rebalance_interval=8,
        rebalance_layers_per_chunk=1,
    ):
        model = torch.nn.ModuleList(layers)
        manager = eplb.initialize_eplb_runtime(SimpleNamespace(model=model))

    x = torch.zeros(ROWS, HIDDEN, device=device)
    ids = torch.zeros(ROWS, TOP_K, dtype=torch.int64, device=device)
    out, launches = torch.zeros(len(layers), ROWS, HIDDEN, device=device), []
    for i, layer in enumerate(layers):
        tables = eplb.eplb_route_tables(layer, device)
        launch = partial(layer.launch, tables, x, ids, out[i])
        if on_gpu:  # recorded once: a replay reads weights and tables by address
            graph = torch.cuda.CUDAGraph()
            # The RCCL groups' watchdog queries its events during the capture.
            with torch.cuda.graph(graph, capture_error_mode="thread_local"):
                launch()
            launch = graph.replay
        launches.append(launch)
    outs, wanted = [], []
    for step in range(STEPS):
        x.copy_(torch.randint(-4, 5, x.shape))
        ids.copy_(IDS if step < LOAD_CHANGES_AT else (IDS + SLOTS) % NUM_EXPERTS)
        manager.monitor.on_forward_start()
        for i, layer in enumerate(layers):
            w13_weight, w2_weight = layer.full[:, ids]
            wanted.append((w13_weight * x[:, None] + w2_weight).sum(dim=1))
            if step % 3:
                launches[i]()
            else:  # a step for ATOM's own path, which gathers the rows
                slots = eplb.eplb_map_and_record_fused(layer, ids.int(), True)
                layer.run(slots.long(), x, out[i])
        outs.append(out.clone())
        manager.monitor.on_forward_end(False, False, dp_group_tokens=ROWS)
        manager.on_forward_pass_end(False, False, dp_group_tokens=ROWS)
    outs = torch.cat(outs)
    dist.all_reduce(outs)
    assert torch.equal(outs, torch.stack(wanted))
    # Two plans on each load: the first moves experts, the second finds no gain.
    assert manager.rebalance_count == 2
    dist.barrier()  # leaving while a peer still exchanges may abort
    dist.destroy_process_group()


def serve_on_ranks(device_type, monkeypatch, tmp_path):
    monkeypatch.setenv("ATOM_EPLB_DECODE_STATS", "1")
    torch.multiprocessing.spawn(_serve, (device_type, tmp_path), nprocs=NUM_RANKS)


def test_experts_move_while_ranks_serve_and_no_output_changes(monkeypatch, tmp_path):
    serve_on_ranks("cpu", monkeypatch, tmp_path)
