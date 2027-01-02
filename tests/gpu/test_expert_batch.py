# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from atom.model_ops.moe import FusedMoE, UnquantizedFusedMoEMethod
from atom.rollout.expert_batch import batches


@pytest.mark.parametrize(
    "fallback", ["", "interleave", "nonuniform", "tp", "unordered", "custom"]
)
def test_expert_batch(fallback):
    module = object.__new__(FusedMoE)
    torch.nn.Module.__init__(module)
    module.moe_parallel_config = SimpleNamespace(
        tp_size=2 if fallback == "tp" else 1,
        ep_size=1,
        tp_rank=0,
    )
    module.expert_map = module.shared_expert_staging = None
    module.quant_method = UnquantizedFusedMoEMethod.__new__(UnquantizedFusedMoEMethod)
    if fallback == "custom":
        module.weight_loader = Mock()
    mapping = {}
    for leaf, shape in (("w13_weight", (6, 8, 4)), ("w2_weight", (6, 4, 4))):
        param = torch.nn.Parameter(
            torch.zeros(shape, dtype=torch.bfloat16, device="cuda")
        )
        setattr(module, leaf, param)
        mapping["m.experts." + leaf] = module, leaf, param
    routes = FusedMoE.make_expert_params_mapping("gate_proj", "down_proj", "up_proj", 6)
    runner = SimpleNamespace(
        _await_readers_of=Mock(),
        _expert_relayout_pending={},
        _get_expert_params_mapping=lambda: [(b, a, i, s) for a, b, i, s in routes],
    )
    data = torch.arange(192, device="cuda").bfloat16().view(4, 3, 4, 4)
    items = [
        ("m." + fragment + "weight", data[i - 1, int(shard[1]) - 1])
        for _, fragment, i, shard in routes
        if 1 <= i <= 4
    ]
    if fallback == "interleave":
        order = [0, 2, 1, 3]
        storage = data[order]
        items = [
            (items[i * 3 + j][0], storage[k, j])
            for k, i in enumerate(order)
            for j in range(3)
        ]
    if fallback == "nonuniform":
        items[-1] = (items[-1][0], items[-1][1].clone())
    if fallback == "unordered":
        items.reverse()
    result = list(batches(runner, items, mapping))
    if fallback not in ("", "interleave"):
        assert result == items
        runner._await_readers_of.assert_not_called()
        assert not runner._expert_relayout_pending
        return
    assert len(result) == 1
    batch = result[0][1]
    assert batch.count == 12
    runner._await_readers_of.assert_not_called()
    batch.apply(runner)
    assert runner._await_readers_of.call_count == 3
    assert torch.equal(module.w13_weight[1:5], torch.cat((data[:, 0], data[:, 2]), 1))
    assert torch.equal(module.w2_weight[1:5], data[:, 1])
    for leaf, shards in (("w13_weight", {"w1", "w3"}), ("w2_weight", {"w2"})):
        assert runner._expert_relayout_pending[module, leaf] == dict.fromkeys(
            range(1, 5), shards
        )
        assert not getattr(module, leaf)[[0, 5]].count_nonzero()
