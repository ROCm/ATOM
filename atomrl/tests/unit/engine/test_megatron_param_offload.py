# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""Megatron engines park their DDP parameter buffers in host memory for a colocated rollout
and get them back bit for bit."""

from __future__ import annotations

import torch
from atomrl.engine.training import megatron_base_engine
from atomrl.engine.training.megatron_base_engine import MegatronBaseEngine


class Buffer:
    def __init__(self, numel: int, seed: int) -> None:
        self.param_data = torch.randn(
            numel, generator=torch.Generator().manual_seed(seed)
        ).to(torch.bfloat16)
        self.grad_data = torch.zeros(numel)


class DDP:
    def __init__(self) -> None:
        self.buffers = [Buffer(10, 0)]
        self.expert_parallel_buffers = [Buffer(6, 1)]


def engine() -> MegatronBaseEngine:
    eng = object.__new__(MegatronBaseEngine)
    eng._ddp = DDP()
    return eng


def test_offloaded_parameters_free_their_storage_and_come_back_bit_identical(
    monkeypatch,
):
    monkeypatch.setattr(
        megatron_base_engine._HostStash, "CHUNK", 8
    )  # several chunks a buffer
    eng = engine()
    dense, experts = eng._ddp.buffers[0], eng._ddp.expert_parallel_buffers[0]
    param = dense.param_data[3:7]  # a parameter is a view of its buffer like this
    want = (dense.param_data.clone(), experts.param_data.clone())

    assert eng.offload_params() == (10 + 6) * 2
    assert dense.param_data.untyped_storage().nbytes() == 0
    assert experts.param_data.untyped_storage().nbytes() == 0
    assert eng.onload_params() == (10 + 6) * 2

    assert torch.equal(dense.param_data, want[0]) and torch.equal(
        experts.param_data, want[1]
    )
    param.fill_(1.0)
    assert dense.param_data[3:7].tolist() == [1.0] * 4


def test_offload_and_onload_are_idempotent():
    eng = engine()
    assert eng.onload_params() == 0.0
    assert eng.offload_params() == (10 + 6) * 2
    assert eng.offload_params() == 0.0
    assert eng.onload_params() == (10 + 6) * 2
    assert eng.onload_params() == 0.0
    eng._ddp.buffers[0].param_data.fill_(2.0)
    assert eng.offload_params() == (10 + 6) * 2
    eng.onload_params()
    assert torch.equal(
        eng._ddp.buffers[0].param_data, torch.full((10,), 2.0, dtype=torch.bfloat16)
    )
