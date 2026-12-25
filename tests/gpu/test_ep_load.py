# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from types import SimpleNamespace

import torch

from atom.model_ops import ep_load
from tools.analyze_ep_load import analyze


def test_ep_load_graph_replay(tmp_path, monkeypatch):
    """Change both ids and the valid prefix under the same captured graph."""
    valid = torch.tensor([3], device="cuda", dtype=torch.int32)
    monkeypatch.setattr(ep_load, "pass_scheduled_tokens_gpu", lambda rows: valid)
    config = SimpleNamespace(
        pipeline_parallel_size=1, eplb_enable=False, fake_eplb=False
    )
    batch = SimpleNamespace(
        total_tokens_num=3, total_seqs_num_prefill=0, total_seqs_num_decode=3
    )
    ids = torch.empty((4, 9), dtype=torch.int32, device="cuda")
    for rank in range(4):
        layer = torch.nn.Module()
        layer.ep_rank, layer.ep_size = rank, 4
        layer.use_ep, layer.dp_size = True, 1
        layer.moe_parallel_config = SimpleNamespace(pcp_merge=False)
        layer.expert_layout = SimpleNamespace(
            num_routed=256, routed_physical_per_rank=64
        )
        layer.expert_map = torch.full((257,), -1, device="cuda", dtype=torch.int32)
        layer.expert_map[rank::4][:64] = torch.arange(64, device="cuda")
        layer.prefix = "model.layers.4.mlp.experts"
        layer.layer_id = None
        layer.top_k = 1
        layer.ep_load_external_top_k = 8
        dump = ep_load.EPLoadDump(layer, config)
        # Counters are captured before any profile window opens.
        assert not dump.active
        # Simulate a shared column, padding and non-contiguous ownership.
        ids.fill_(-1)
        ids[:, 8] = 0
        layer.ep_load(ids)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            layer.ep_load(ids)
        # A profile window: replays outside it write nothing.
        dump.start(tmp_path / f"rank_{rank}")
        for i, n in enumerate([3, 1, 2, 3]):
            valid.fill_(n)
            batch.total_tokens_num = batch.total_seqs_num_decode = n
            ids[:, :8] = torch.arange(8, device="cuda") * 4 + i
            dump.counts.zero_()
            graph.replay()
            dump.submit(batch)
        dump.close()
    for row in analyze(tmp_path):
        assert row["layer_id"] == 4
        local = row["forward_id"] == row["rank"]
        assert row["active_experts"] == (8 if local else 0)
        assert row["routes"] == (row["tokens"] * 8 if local else 0)
