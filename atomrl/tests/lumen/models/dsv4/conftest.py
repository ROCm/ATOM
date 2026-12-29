# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

from __future__ import annotations

import os

import pytest


@pytest.fixture(autouse=True)
def chunked_indexer_scores(monkeypatch):
    """The V4Indexer's chunked scorer: aiter's ``indexer_fwd`` is not installed on CPU."""
    monkeypatch.setenv("LUMEN_DSV4_INDEXER_CHUNKED", "1")


@pytest.fixture(scope="module")
def dsv4():
    """The real DSV4 attention and indexer-training modules on CPU (``dsv4_attention_cpu``)."""
    pytest.importorskip("torch")
    from .dsv4_attention_cpu import dsv4_modules

    yield from dsv4_modules()


@pytest.fixture(scope="module")
def pg_collection():
    import torch.distributed as dist
    from megatron.core import parallel_state
    from megatron.core.process_groups_config import ProcessGroupCollection

    created = not dist.is_initialized()
    if created:
        os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
        os.environ.setdefault("MASTER_PORT", "29543")
        dist.init_process_group("gloo", rank=0, world_size=1)
    parallel_state.initialize_model_parallel(1, 1)
    yield ProcessGroupCollection.use_mpu_process_groups()
    parallel_state.destroy_model_parallel()
    if created:
        dist.destroy_process_group()


@pytest.fixture
def logger(dsv4, monkeypatch):
    log = dsv4.training.DSV4IndexerLossLogger
    monkeypatch.setattr(log, "num_layers", 1)
    monkeypatch.setattr(log, "values", None)
    return log
