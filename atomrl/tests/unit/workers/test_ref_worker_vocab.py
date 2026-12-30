# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

import sys
from types import SimpleNamespace

import torch

try:
    import resource  # noqa: F401
except ModuleNotFoundError:
    sys.modules["resource"] = SimpleNamespace(
        RUSAGE_SELF=0,
        getrusage=lambda _: SimpleNamespace(ru_maxrss=0),
    )

from atomrl.core.protocol import DataProto
from atomrl.engine.training import packing
from atomrl.workers.ref_worker import RefPolicyWorker


class _TailHeavyModel:
    def __call__(self, input_ids):
        logits = torch.zeros((*input_ids.shape, 8))
        logits[..., 5:] = 20
        return logits


def test_ref_worker_masks_padded_vocab_tail(monkeypatch):
    monkeypatch.setenv("ATOMRL_CONSISTENT", "0")
    monkeypatch.setenv("ATOMRL_TRAIN_VOCAB_MASK", "5")
    packing.reset_env_cache()
    worker = object.__new__(RefPolicyWorker)
    worker._model = _TailHeavyModel()
    worker._device = torch.device("cpu")
    batch = DataProto(tensors={"input_ids": torch.tensor([[0, 1, 2]])})
    try:
        result = worker.compute_log_probs(batch).tensors["ref_log_probs"]
        expected = torch.full((1, 2), -torch.log(torch.tensor(5.0)))
        torch.testing.assert_close(result, expected)
    finally:
        packing.reset_env_cache()
