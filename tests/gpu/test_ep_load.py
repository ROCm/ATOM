# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""Live physical counters and snapshot order under HIP graph replay."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from atom.model_ops import ep_load, ep_load_counter, eplb
from atom.model_ops import ep_load_format as fmt
from atom.model_ops.expert_load_stats import ExpertLoadStats
from atom.model_ops.fused_moe.expert_layout import MoEExpertLayout, determine_expert_map
from atom.model_ops.fused_moe.shared_expert_dispatch import remap_topk_to_dispatch
from tools.analyze_ep_load import analyze


def _config(rank=0, dp=False, placed=False):
    return SimpleNamespace(
        torch_profiler_dir="unused",
        compilation_config=SimpleNamespace(traced_files=set()),
        pipeline_parallel_size=1,
        prefill_context_parallel_size=1,
        sequence_parallel_size=1,
        tensor_parallel_size=1 if dp else 2,
        enable_dp_attention=dp,
        enable_tbo=False,
        enable_tbo_decode=False,
        enable_rapidserve=False,
        fake_eplb=False,
        eplb_enable=placed,
        enable_dwdp=False,
        is_multinode_tp=False,
        parallel_config=SimpleNamespace(
            data_parallel_size=2 if dp else 1,
            data_parallel_rank=rank if dp else 0,
            data_parallel_size_local=2 if dp else 1,
        ),
    )


def _layer(rank=0, dp=False, redundant=0, shared=0, placed=False):
    layer = torch.nn.Module()
    layer.layer_id, layer.ep_size, layer.ep_rank = 0, 2, rank
    layer.use_ep, layer.ep_load, layer.top_k = True, None, 2
    layer.gathers_dp_rows = False
    layer.dp_size, layer.dp_rank = (2, rank) if dp else (1, 0)
    layer.moe_parallel_config = SimpleNamespace(
        dp_logical_ratio=1,
        pcp_merge=False,
        use_all2all_kernels=dp,
    )
    layer.expert_layout = MoEExpertLayout.make(
        num_routed=8,
        ep_size=2,
        num_fused_shared_experts=shared,
        num_configured_redundant=redundant,
        use_all2all=dp,
        eplb_enabled=placed or bool(redundant),
    )
    width = layer.expert_layout.num_routed_physical
    layer.expert_map = determine_expert_map(2, rank, width)[1].cuda()
    layer.quant_method = SimpleNamespace(apply=lambda **kw: kw["topk_ids"])
    return layer


def _batch(num_tokens):
    return SimpleNamespace(
        is_dummy_run=False,
        total_tokens_num=num_tokens,
        total_seqs_num_prefill=0,
        total_seqs_num_decode=num_tokens,
    )


def _sync(*tokens):
    return SimpleNamespace(scheduled_tokens_per_dp_rank=np.array(tokens, np.int32))


@pytest.mark.parametrize("compiled", [False, True])
def test_ep_load_graph_replay(tmp_path, monkeypatch, compiled):
    """Live prefix and assignments change inside one capture. No duplicate TP load."""
    valid = torch.tensor([3], device="cuda", dtype=torch.int32)
    monkeypatch.setattr(ep_load_counter, "pass_scheduled_tokens_gpu", lambda _: valid)
    for rank in range(2):
        layer = _layer(rank)
        graph = torch.cuda.CUDAGraph()
        runner = SimpleNamespace(
            model=layer,
            config=_config(rank),
            run_model=lambda x, batch, replay=graph.replay: replay(),
        )
        ep_load.attach_ep_load(runner)
        dump = runner.ep_load_dump
        ids = torch.zeros((5, 3), device="cuda", dtype=torch.int32)
        ids[:, 2] = 6  # extra column is outside the routed top-k

        def route(ids):
            return ids.float(), ids

        # Same opaque op used in Muse's traced outer router.
        call = ep_load._after_route(route, layer.ep_load)
        if compiled:
            call = torch.compile(call, fullgraph=True, backend="inductor")
        call(ids)
        with torch.cuda.graph(graph):
            call(ids)
        runner.step_dp_sync = _sync(3)
        runner.run_model(ids, _batch(3))
        assert not dump.stats.counts.any()
        dump.stats.counts.fill_(2**31 - 1)
        dump.start(tmp_path / f"rank_{rank}")
        for index, num_tokens in enumerate((3, 1, 4, 2)):
            ids[:, 0] = index
            ids[:, 1] = index + 4
            valid.fill_(num_tokens)
            runner.step_dp_sync = _sync(num_tokens)
            runner.run_model(ids, _batch(num_tokens))
            # The test replays a single tiny op with no decoder between passes.
            # Pace the producer here; CPU tests cover the saturated queue.
            dump.slots[index % 2][2].result(timeout=10)
        dump.close()
        graph.replay()
        assert int(dump.stats.counts.sum()) == 4
    rows = list(analyze(tmp_path))
    assert [row["routes"] for row in rows] == [3, 3, 1, 1, 4, 4, 2, 2]
    assert [row["hottest_expert"] for row in rows] == [0, 4, 1, 5, 2, 6, 3, 7]
    assert [row["step_id"] for row in rows[::2]] == [1, 2, 3, 4]


def test_multiple_counter_blocks_split_rows_and_mask_the_tail(monkeypatch):
    # 87 * 6 = 522 assignments: two block boundaries inside rows and a
    # partial third block. The last physical row is padding with valid IDs.
    stats = ExpertLoadStats(1, 17, "cuda")
    stats.set_profiling(True)
    record = stats.bind_record(0, 17, 6, gathered=False)
    valid = torch.tensor([87], device="cuda", dtype=torch.int32)
    monkeypatch.setattr(ep_load_counter, "pass_scheduled_tokens_gpu", lambda _: valid)
    ids = torch.arange(88 * 6, dtype=torch.int32).view(88, 6) % 17
    ids.view(-1)[255:258] = torch.tensor([-1, 17, 16])
    ids.view(-1)[511:514] = torch.tensor([3, 3, 3])
    ids[-1].fill_(0)
    record(ids.cuda())
    live = ids[:87].flatten()
    expected = torch.bincount(live[(live >= 0) & (live < 17)], minlength=17)
    assert stats.counts[0].tolist() == expected.tolist()


@pytest.mark.parametrize(
    "shape, columns",
    [((4,), 1), ((2, 2, 1), 2), ((2, 3), 0), ((2, 3), -1), ((0, 1), 2)],
)
def test_counter_rejects_invalid_input(shape, columns):
    stats = ExpertLoadStats(1, 8, "cuda")
    record = stats.bind_record(0, 8, columns, gathered=True)
    with pytest.raises(ValueError, match="cannot hold"):
        record(torch.empty(shape, device="cuda", dtype=torch.int32))


def test_empty_counter_skips_row_lookup_and_launch(monkeypatch):
    stats = ExpertLoadStats(1, 8, "cuda")
    stats.set_profiling(True)
    stats.counts.fill_(7)
    record = stats.bind_record(0, 8, 2, gathered=False)
    monkeypatch.setattr(ep_load_counter, "pass_scheduled_tokens_gpu", None)
    monkeypatch.setattr(ep_load_counter, "_ep_load_count", None)
    record(torch.empty((0, 2), device="cuda", dtype=torch.int32))
    assert stats.counts.tolist() == [[7] * 8]


def test_gathered_noncontiguous_ids_ignore_padding_and_local_prefix(monkeypatch):
    valid = torch.tensor([1], dtype=torch.int32, device="cuda")
    monkeypatch.setattr(ep_load_counter, "pass_scheduled_tokens_gpu", lambda _: valid)
    stats = ExpertLoadStats(1, 8, "cuda")
    stats.set_profiling(True)
    record = stats.bind_record(0, 8, 2, gathered=True)
    ids = torch.tensor(
        [[1, -1, 6, 8], [3, -1, 7, -2]], device="cuda", dtype=torch.int32
    ).T
    record(ids)
    assert stats.counts.tolist() == [[0, 1, 0, 1, 0, 0, 1, 1]]
    with pytest.raises(ValueError, match="cannot hold"):
        record(ids[:, :1])


@pytest.mark.parametrize("placed", [False, True])
def test_shared_slots_and_padding_at_the_dispatch_boundary(
    tmp_path, monkeypatch, placed
):
    for rank in range(2):
        layer = _layer(rank, dp=True, shared=1, placed=placed)
        manager = None
        if placed:
            monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
            manager = eplb.EPLBManager(
                enabled=True,
                monitor=monitor,
                rebalance_interval=8,
                rebalance_min_balancedness=1.0,
                rebalance_balancedness_agg="min",
            )
            manager.target.layers = {0: layer}
            manager.replica_spread = 2, rank
            manager.live_metadata = eplb.ExpertLocationMetadata.from_trivial(
                num_layers=1,
                num_logical_experts=9,
                num_physical_experts=10,
                ep_size=2,
                ep_rank=rank,
                device=torch.device("cuda"),
            )
            monitor.initialize_for_metadata(manager.live_metadata)
            monkeypatch.setattr(eplb, "_MANAGER", manager)
            monkeypatch.setattr(eplb, "_PLACED_LAYERS", {layer: manager.target})

        def run_model(ids, batch, layer=layer, rank=rank):
            weights = torch.ones_like(ids, dtype=torch.float32)
            if placed:
                _, physical = eplb.eplb_append_shared_map_and_record_fused(
                    layer, weights, ids, 1, 8, 1.0
                )
            else:
                _, physical = remap_topk_to_dispatch(
                    weights, ids, 8, 4, rank * 5 + 4, 1, 1.0
                )
            return layer.quant_method.apply(topk_ids=physical)

        runner = SimpleNamespace(
            model=layer,
            config=_config(rank, dp=True, placed=placed),
            step_dp_sync=_sync(1, 1),
            run_model=run_model,
        )
        ep_load.attach_ep_load(runner, manager)
        dump = runner.ep_load_dump
        dump.start(tmp_path / f"dp{rank}_tp0")
        ids = torch.tensor([[0, 6], [-1, -1]], device="cuda", dtype=torch.int32)
        physical = runner.run_model(ids, _batch(1))
        dump.close()
        assert physical[1].tolist() == [-1, -1, -1]
    rows = list(analyze(tmp_path))
    assert [row["routes"] for row in rows] == ([1, 3] if placed else [2, 2])
    assert [row["shared_routes"] for row in rows] == ([0, 2] if placed else [1, 1])


def test_fused_eplb_replay_survives_commits_and_freeze(tmp_path, monkeypatch):
    """Use actual fused placement on one GPU for two simulated sender ranks."""
    for rank in range(2):
        layer = _layer(rank, dp=True, redundant=2)
        monitor = eplb.ExpertLoadMonitor(enabled=True, window_size=2)
        manager = eplb.EPLBManager(
            enabled=True,
            monitor=monitor,
            rebalance_interval=8,
            rebalance_min_balancedness=1.0,
            rebalance_balancedness_agg="min",
        )
        manager.target.layers = {0: layer}
        manager.replica_spread = 2, rank
        meta = eplb.ExpertLocationMetadata.from_trivial(
            num_layers=1,
            num_logical_experts=8,
            num_physical_experts=10,
            ep_size=2,
            ep_rank=rank,
            device=torch.device("cuda"),
        )
        manager.live_metadata = meta
        monitor.initialize_for_metadata(meta)
        monkeypatch.setattr(eplb, "_MANAGER", manager)
        monkeypatch.setattr(eplb, "_PLACED_LAYERS", {layer: manager.target})
        ids = torch.tensor([[0, 1], [-1, -1]], device="cuda", dtype=torch.int32)
        graph = torch.cuda.CUDAGraph()
        runner = SimpleNamespace(
            model=layer,
            config=_config(rank, dp=True, placed=True),
            run_model=lambda x, batch, replay=graph.replay: replay(),
            step_dp_sync=_sync(1, 1),
        )
        ep_load.attach_ep_load(runner, manager)
        dump = runner.ep_load_dump
        assert layer.ep_load is None and dump.stats.counts is monitor._cur_pass_count
        eplb.eplb_map_and_record_fused(layer, ids)
        with torch.cuda.graph(graph):
            physical = eplb.eplb_map_and_record_fused(layer, ids)
        directory = tmp_path / f"dp{rank}_tp0"
        dump.start(directory)
        monitor.on_forward_start()
        runner.run_model(ids, _batch(1))
        monitor.on_forward_end(False)
        assert physical.tolist()[0] == ([0, 1] if rank == 0 else [8, 9])
        before = monitor._expert_load_window.clone()
        monitor.set_recording(False)
        # Swap logical IDs 0 and 2 in all replicas of the live placement.
        perm = torch.tensor([2, 1, 0, 3, 4, 5, 6, 7], device="cuda")
        updated = manager._new_metadata(
            perm[meta.physical_to_logical_map.long()].int(),
            meta.logical_to_physical_map[:, perm],
            meta.logical_replica_count[:, perm],
        )
        meta.update(updated, [0])
        manager._committed(0)
        dump.slots[1][2].result(timeout=10)
        for _ in range(2):
            monitor.on_forward_start()
            runner.run_model(ids, _batch(1))
            monitor.on_forward_end(False)
            assert physical.tolist()[0] == ([2, 1] if rank == 0 else [2, 9])
        dump.close()
        assert monitor.record_flag().item() == 0
        assert torch.equal(monitor._expert_load_window, before)
        _, records, _ = fmt.read_dump(next(directory.glob("*.bin")))
        assert records["map_version"].tolist() == [0, 1, 1, 1]
    rows = list(analyze(tmp_path))
    assert [row["routes"] for row in rows] == [2, 2, 3, 1, 3, 1]
    assert [row["hottest_expert"] for row in rows] == [0, 0, 0, 1, 0, 1]
