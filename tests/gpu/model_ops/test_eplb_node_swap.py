# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""EPLB's "node_swap" policy on GPUs: experts of 17.5 MB move over RCCL between
two replays of captured graphs that read weights and slot tables by address,
while the host runs ahead of the device. Every replay's whole-number output has
to be that of the experts as loaded. The plan, the gather and the refusals are
in tests/test_eplb_node_swap.py, whose stand-ins this file uses."""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
from test_eplb_node_swap import (
    LAYER_IDS,
    PER_RANK,
    ROWS,
    TOP_K,
    _config,
    _free_port,
    _Layer,
    _owner,
    _routes,
    eplb,
)

RANKS, STEPS = 4, 150
NAMES = ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
EXPERT_BYTES = (11_010_048, 688_128, 5_505_024, 344_064)  # Kimi-K3.1's, MXFP4


def _expert(layer_id, expert, device):
    g = torch.Generator(device=device).manual_seed(1000 * layer_id + expert)
    return [
        torch.randint(0, 256, (n,), dtype=torch.uint8, device=device, generator=g)
        for n in EXPERT_BYTES
    ]


def _digest(tensors):
    """Of each row's bytes, the sum of its 64-bit words (it may wrap)."""
    return sum(t.view(torch.int64).sum(dim=1) for t in tensors)


def _record(layer, rank, x, ids, out, busy):
    """A captured launch of ``layer``: this rank's part of each row's sum over its
    experts, digest times x, and the rows its slots took."""
    slot_of_expert, slot_rows = eplb.eplb_launch_tables(layer)
    weights = [getattr(layer, name) for name in NAMES]
    graph = torch.cuda.CUDAGraph()
    # As the engine records: the watchdog thread of the RCCL groups queries its
    # events in this process, which another mode calls an error in a capture.
    with torch.cuda.graph(graph, capture_error_mode="thread_local"):
        for _ in range(8):  # the device falls behind the host
            busy.copy_(torch.tanh(busy @ busy))
        slots = torch.where(ids >= 0, slot_of_expert[ids.clamp(min=0).long()], -1)
        mine = slots // PER_RANK == rank
        local = torch.where(mine, slots % PER_RANK, 0).long()
        out.copy_((_digest(weights)[local] * mine * x[:, None]).sum(dim=1))
        slot_rows.scatter_add_(0, local.view(-1), mine.view(-1).to(torch.int32))
    return graph


def _serve(rank, port, result_dir):
    os.environ["MASTER_ADDR"], os.environ["MASTER_PORT"] = "127.0.0.1", str(port)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", rank=rank, world_size=RANKS)
    group = SimpleNamespace(
        device_group=dist.group.WORLD,
        cpu_group=dist.new_group(backend="gloo"),
        world_size=RANKS,
        rank_in_group=rank,
    )
    from aiter.dist import parallel_state

    parallel_state.get_ep_group = parallel_state.get_dp_group = lambda: group
    config = _config()
    eplb.get_current_atom_config = lambda: config
    experts = PER_RANK * RANKS
    layers, digests = [], []
    for layer_id in LAYER_IDS:
        loaded = [_expert(layer_id, e, device) for e in range(experts)]
        digests.append(
            torch.cat([_digest([t[None] for t in expert]) for expert in loaded])
        )
        mine = loaded[rank * PER_RANK : (rank + 1) * PER_RANK]
        layer = _Layer(
            layer_id=layer_id,
            use_ep=True,
            global_num_experts=experts,
            num_redundant_experts=0,
            num_fused_shared_experts=0,
            top_k=TOP_K,
            ep_size=RANKS,
            ep_rank=rank,
            quant_method=SimpleNamespace(places_experts=True),
            **{name: torch.stack(t) for name, t in zip(NAMES, zip(*mine))},
        )
        launch = eplb.ExpertLaunch(tile_rows=4, max_rows=ROWS, node_ranks=RANKS // 2)
        eplb.own_expert_launch(layer, launch)
        layers.append(layer)
        del loaded, mine
    manager = eplb.initialize_eplb_runtime(_owner(layers))

    rows, busy = RANKS * ROWS, torch.rand(4096, 4096, device=device) / 4096
    busy @ busy  # the BLAS library starts here, not inside a capture
    x = torch.zeros(len(layers), rows, dtype=torch.int64, device=device)
    ids = torch.zeros(len(layers), rows, TOP_K, dtype=torch.int32, device=device)
    out = torch.zeros(len(layers), rows, dtype=torch.int64, device=device)
    graphs = [
        _record(layer, rank, x[i], ids[i], out[i], busy)
        for i, layer in enumerate(layers)
    ]
    outs = torch.zeros(STEPS, *out.shape, dtype=torch.int64, device=device)
    want = torch.zeros_like(outs)
    moves, move = [], manager._move

    def timed_move(*args, **kwargs):
        before, after = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        began = time.perf_counter()
        before.record()
        move(*args, **kwargs)
        after.record()
        moves.append((1000 * (time.perf_counter() - began), before, after))

    manager._move = timed_move

    class Runner:
        step_dp_sync = SimpleNamespace(
            any_rank_has_prefill=False,
            scheduled_tokens_per_dp_rank=np.full(RANKS, ROWS, dtype=np.int32),
        )

        @torch.inference_mode()
        @eplb.with_eplb_forward_monitor
        def forward(self, batch, step):
            for graph in graphs:
                graph.replay()
            outs[step].copy_(out)

    runner = Runner()
    batch = SimpleNamespace(
        is_dummy_run=False, total_tokens_num_prefill=0, total_tokens_num_decode=ROWS
    )
    hidden = []
    for step in range(STEPS):
        routed = [
            [_routes(step, i, r, RANKS)[::2] for r in range(RANKS)] for i in LAYER_IDS
        ]
        for i, of_ranks in enumerate(routed):
            x[i].copy_(torch.cat([t[:, 0] for t, _ in of_ranks]).long().to(device))
            ids[i].copy_(torch.cat([t for _, t in of_ranks]).to(device))
            picked = digests[i][ids[i].long()]
            want[step, i] = (picked * x[i][:, None]).sum(dim=1)
        began = time.perf_counter()
        runner.forward(batch, step)
        hidden.append(1000 * (time.perf_counter() - began))
    dist.all_reduce(outs)
    problems = [] if torch.equal(outs, want) else ["an output differs"]
    if manager.rebalance_count < 2:  # the load changes at step 90
        problems.append(f"{manager.rebalance_count} rebalances")
    placed = manager.live_metadata.physical_to_logical_map
    for i, layer in enumerate(layers):
        here = placed[layer.layer_id].view(RANKS, PER_RANK)[rank].long()
        if not torch.equal(
            _digest([getattr(layer, n) for n in NAMES]), digests[i][here]
        ):
            problems.append(f"layer {layer.layer_id}: weights and table do not fit")
    on_device = [before.elapsed_time(after) for _, before, after in moves]
    with open(os.path.join(result_dir, f"r{rank}"), "w") as f:
        f.write("\n".join(problems) or "ok")
    print(
        f"rank {rank}: {len(moves)} layers moved, on the device "
        f"{max(on_device):.2f} ms at most, on the host {max(m[0] for m in moves):.2f} ms "
        f"at most; a forward's host time {np.median(hidden):.2f} ms",
        flush=True,
    )
    dist.barrier()
    dist.destroy_process_group()


@pytest.mark.multi_gpu(RANKS)
def test_experts_move_between_replays_and_no_output_changes(tmp_path):
    torch.multiprocessing.spawn(
        _serve, args=(_free_port(), str(tmp_path)), nprocs=RANKS
    )
    assert {(tmp_path / f"r{r}").read_text() for r in range(RANKS)} == {"ok"}
