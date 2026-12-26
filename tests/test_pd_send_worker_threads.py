# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""A Mooncake send worker takes one OpenMP thread: a staged transfer pins its
gather index in the worker, a host copy of one int64 per token row or page,
which past ATen's grain size (32768 elements) would otherwise fork a team of
torch's intra-op size in the worker."""

import pytest
import torch
from aiter_stub import stubbed_aiter

with stubbed_aiter():
    from atom.kv_transfer.disaggregation.mooncake import mooncake_connector as mc

# Past ATen's grain size, so the copy below is a parallel region wherever the
# thread has a team.
_NUM_SOURCE_UNITS = 200_000
_CUDA_DEVICE = 3


def _copy_a_gather_index_then_report() -> int:
    """What `Tensor.pin_memory` runs on the host: a `copy_` of the index."""
    source_units = torch.arange(_NUM_SOURCE_UNITS, dtype=torch.int64)
    pinned = torch.empty_like(source_units).copy_(source_units)
    assert int(pinned[-1]) == _NUM_SOURCE_UNITS - 1
    return torch.get_num_threads()


@pytest.fixture
def send_connector(monkeypatch):
    """A connector with what its send threads' setup reads, on a host with no
    GPU: the devices `torch.cuda.set_device` was called with are recorded."""
    devices = []
    monkeypatch.setattr(mc.torch.cuda, "set_device", devices.append)
    connector = mc.MooncakeConnector.__new__(mc.MooncakeConnector)
    connector._num_send_workers = 2
    connector._cuda_device = _CUDA_DEVICE
    return connector, devices


def test_mooncake_send_workers_run_one_omp_thread(send_connector):
    default = torch.get_num_threads()
    if default < 2:
        pytest.skip("one intra-op thread already: nothing to tell apart")
    connector, devices = send_connector
    pool = connector._make_send_executor()
    try:
        sends = [pool.submit(_copy_a_gather_index_then_report) for _ in range(4)]
        assert [send.result() for send in sends] == [1, 1, 1, 1]
        # Each worker still selects the connector's device.
        assert devices and set(devices) == {_CUDA_DEVICE}
        # The setting is each pool thread's own.
        assert torch.get_num_threads() == default
    finally:
        pool.shutdown()
