# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""An offload worker's save and load threads take one OpenMP thread each: a
tier save or load of a prompt past ATen's grain size (32768 tokens) sums a
mask that long, which would otherwise fork a team of torch's intra-op size in
the thread, in every TP rank."""

from types import SimpleNamespace

import pytest
import torch

from atom.kv_transfer import progress_doorbell
from atom.kv_transfer.offload._offload_common import LoadExecutor, OffloadWorkerMixin

# Past ATen's grain size, so the sum below is a parallel region wherever the
# thread has a team.
_PROMPT_TOKENS = 200_000


def _sum_a_prompt_mask_then_report() -> int:
    mask = torch.ones(_PROMPT_TOKENS, dtype=torch.bool)
    assert mask.long().sum().item() == _PROMPT_TOKENS
    return torch.get_num_threads()


class _NoPush:
    """Stands in for the worker's push to its engine's doorbell channel."""

    def __init__(self, addr):
        self.addr = addr

    def send_bytes(self, data):
        pass


@pytest.fixture(autouse=True)
def _no_doorbell():
    progress_doorbell.install(None)
    yield
    progress_doorbell.install(None)


# The load pool is `LoadExecutor` where the worker's engine serves a doorbell
# and an `OffloadExecutor` otherwise: both.
@pytest.mark.parametrize("doorbell_addr", [None, "ipc://engine-doorbell"])
def test_offload_save_and_load_threads_run_one_omp_thread(monkeypatch, doorbell_addr):
    default = torch.get_num_threads()
    if default < 2:
        pytest.skip("one intra-op thread already: nothing to tell apart")
    monkeypatch.setattr(progress_doorbell, "PushSender", _NoPush)
    worker = OffloadWorkerMixin()
    worker._init_worker_common(
        SimpleNamespace(
            kv_transfer_config={"kv_role": "offload"},
            kv_progress_doorbell_addr=doorbell_addr,
        ),
        save_workers=1,
        load_workers=2,
    )
    try:
        assert isinstance(worker._load_executor, LoadExecutor) is (
            doorbell_addr is not None
        )
        loads = [
            worker._load_executor.submit(_sum_a_prompt_mask_then_report)
            for _ in range(4)
        ]
        save = worker._save_executor.submit(_sum_a_prompt_mask_then_report)
        assert [job.result() for job in loads] == [1, 1, 1, 1]
        assert save.result() == 1
        # The setting is each pool thread's own.
        assert torch.get_num_threads() == default
    finally:
        worker.close()
