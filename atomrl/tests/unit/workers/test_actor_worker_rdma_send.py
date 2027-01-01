# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The dtype send_weights_rdma puts on the wire for an FSDP2 trainer's weights."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import atomrl.engine.inference.rdma_weight_transfer as rdma
import pytest
import torch
from atomrl.workers.actor_worker import AtomActorWorker

_PARAMS = [
    ("model.embed_tokens.weight", torch.zeros(4, 2, dtype=torch.float32)),
    ("model.norm.weight", torch.zeros(2, dtype=torch.bfloat16)),
]


def _sent_dtypes(monkeypatch) -> dict[str, torch.dtype]:
    sent: dict[str, torch.dtype] = {}

    def fake_send(group, weights, *, bucket_size_bytes, version):
        sent.update((name, tensor.dtype) for name, tensor in weights)
        return {"buckets": 1.0}

    monkeypatch.setattr(rdma, "send_weight_stream", fake_send)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    worker = SimpleNamespace(
        _engine=SimpleNamespace(
            get_per_tensor_param=lambda **kw: (iter(_PARAMS), None),
            offload_exported_params=lambda: None,
        ),
        rank=0,
        _rdma_weight_group=object(),
    )
    worker._broadcast_weights_rdma = functools.partial(
        AtomActorWorker._broadcast_weights_rdma, worker
    )
    AtomActorWorker.send_weights_rdma(worker, version=1, bucket_size_mb=1)
    return sent


def test_fp32_weights_go_out_as_bf16(monkeypatch) -> None:
    monkeypatch.delenv("ATOMRL_SYNC_FP32", raising=False)
    assert _sent_dtypes(monkeypatch) == {
        "model.embed_tokens.weight": torch.bfloat16,
        "model.norm.weight": torch.bfloat16,
    }


def test_sync_fp32_keeps_them_fp32(monkeypatch) -> None:
    monkeypatch.setenv("ATOMRL_SYNC_FP32", "1")
    assert _sent_dtypes(monkeypatch)["model.embed_tokens.weight"] == torch.float32


@pytest.mark.parametrize("rank", [0, 1])
def test_the_export_is_offloaded_after_the_send_even_when_it_fails(
    monkeypatch, rank
) -> None:
    """Rank 0 sends and its send raises; rank 1 drains the export and returns."""
    events: list[str] = []

    def failing_send(group, weights, *, bucket_size_bytes, version):
        for name, _ in weights:
            events.append(name)
        raise RuntimeError("the receivers left")

    monkeypatch.setattr(rdma, "send_weight_stream", failing_send)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    def params():
        for name, tensor in _PARAMS:
            events.append(f"export {name}")
            yield name, tensor

    worker = SimpleNamespace(
        _engine=SimpleNamespace(
            get_per_tensor_param=lambda **kw: (params(), None),
            offload_exported_params=lambda: events.append("offload"),
        ),
        rank=rank,
        _rdma_weight_group=object(),
    )
    worker._broadcast_weights_rdma = functools.partial(
        AtomActorWorker._broadcast_weights_rdma, worker
    )
    if rank == 0:
        with pytest.raises(RuntimeError, match="receivers left"):
            AtomActorWorker.send_weights_rdma(worker, version=1, bucket_size_mb=1)
    else:
        assert AtomActorWorker.send_weights_rdma(
            worker, version=1, bucket_size_mb=1
        ) == {"writer": False}
    assert events[-1] == "offload"
    assert events.count("offload") == 1
    assert "export model.norm.weight" in events
