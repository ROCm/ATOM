# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors
"""ModelRunner's distributed setup (aiter's process groups, one GPU a rank)
rendezvouses on the managed store, and on a standalone rank zero's. The
store's own tests are in tests/test_distributed_store.py."""

from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
from test_distributed_store import _assert_port_owned, _spawn_workers, core_manager

from atom.config import ParallelConfig


@pytest.fixture
def manager(monkeypatch):
    with core_manager(monkeypatch) as manager:
        yield manager


def _model_runner_worker(pc, layout, global_rank):
    from aiter import destroy_dist_env
    from aiter.dist.parallel_state import (
        get_dp_group,
        get_pcp_group,
        get_pp_group,
        get_tp_group,
    )

    from atom.model_engine.model_runner import ModelRunner

    tp, pp, dp, pcp, dcp = layout
    stage_span = tp * pcp
    pc.data_parallel_rank = global_rank // (pp * stage_span)
    pc.data_parallel_rank_local = pc.data_parallel_rank
    pc.pipeline_parallel_rank = global_rank // stage_span % pp
    config = SimpleNamespace(
        parallel_config=pc,
        tensor_parallel_size=tp,
        sequence_parallel_size=1,
        tp_world_size=tp,
        pipeline_parallel_size=pp,
        prefill_context_parallel_size=pcp,
        pcp_group_size=pcp,
        decode_context_parallel_size=dcp,
        is_multinode_tp=False,
        tp_rank_start=0,
        disable_custom_all_reduce=False,
        master_addr="127.0.0.1",
        port=0,
    )
    runner = ModelRunner.__new__(ModelRunner)
    runner._return_routed_experts = False
    runner._routed_experts_capturer = None
    runner.config = config
    runner._setup_device_and_distributed(global_rank % stage_span, config)
    try:
        assert dist.get_rank() == global_rank
        assert dist.get_world_size() == tp * pp * dp * pcp
        assert get_tp_group().world_size == tp
        assert get_pp_group().world_size == pp
        assert get_dp_group().world_size == dp
        assert get_pcp_group().world_size == pcp
        value = torch.tensor(global_rank + 1, device=runner.device)
        dist.all_reduce(value)
        world_size = dist.get_world_size()
        assert value.item() == world_size * (world_size + 1) // 2
        torch.cuda.synchronize()
    finally:
        destroy_dist_env()


def _layout(tp, pp, dp, pcp, dcp, *, id):
    """A (tp, pp, dp, pcp, dcp) case, its ranks one GPU each."""
    return pytest.param(
        (tp, pp, dp, pcp, dcp), id=id, marks=pytest.mark.multi_gpu(tp * pp * dp * pcp)
    )


@pytest.mark.parametrize(
    "layout",
    [
        _layout(2, 1, 1, 1, 1, id="tp"),
        _layout(1, 1, 2, 1, 1, id="dp"),
        _layout(2, 1, 2, 1, 1, id="tp_dp"),
        _layout(1, 2, 1, 1, 1, id="pp"),
        _layout(1, 1, 1, 2, 1, id="pcp"),
        _layout(2, 1, 1, 1, 2, id="dcp"),
        _layout(1, 1, 8, 1, 1, id="dp8"),
    ],
)
def test_model_runner_connects_to_managed_store(manager, layout):
    tp, pp, dp, pcp, _ = layout
    world_size = tp * pp * dp * pcp
    config = SimpleNamespace(parallel_config=ParallelConfig(data_parallel_size=dp))
    manager._start_distributed_store(config)
    _spawn_workers(
        _model_runner_worker,
        [(config.parallel_config, layout, rank) for rank in range(world_size)],
    )
    _assert_port_owned(config.parallel_config.data_parallel_base_port)


@pytest.mark.multi_gpu(2)
def test_standalone_model_runner_keeps_rank_zero_rendezvous(manager):
    from atom.utils import get_open_port

    # Standalone callers choose a shared endpoint without a CoreManager.
    pc = ParallelConfig(data_parallel_base_port=get_open_port())
    assert not pc._managed_distributed_store
    _spawn_workers(
        _model_runner_worker, [(pc, (2, 1, 1, 1, 1), rank) for rank in range(2)]
    )
