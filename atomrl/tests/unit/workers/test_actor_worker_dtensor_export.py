# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
# Copyright (c) 2026 ATOM Project Contributors

"""The actor's weight exports: FSDP2 yields DTensor shards to weight sync and the
export must write whole tensors, and every consumer of an export gives back what
the engine loaded for it (``offload_exported_params``) once it is done, also
when the export or the consumer raises."""

from __future__ import annotations

import functools
from types import SimpleNamespace

import atomrl.engine.inference.rdma_weight_transfer as rdma
import pytest
import safetensors.torch
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from atomrl.workers.actor_worker import AtomActorWorker

_WORLD = 2
_SHAPES = {
    "model.embed_tokens.weight": (6, 4),
    "model.norm.weight": (8,),
}


def _full(name: str, shape: tuple[int, ...]) -> torch.Tensor:
    generator = torch.Generator().manual_seed(len(name))
    return torch.randn(shape, generator=generator)


class _ShardedEngine:
    def __init__(self, mesh) -> None:
        self._mesh = mesh

    def get_per_tensor_param(self):
        from torch.distributed.tensor import Shard, distribute_tensor

        def params():
            for name, shape in _SHAPES.items():
                yield name, distribute_tensor(
                    _full(name, shape), self._mesh, [Shard(0)]
                )

        return params(), None

    def offload_exported_params(self) -> None:
        pass


def _export_rank(rank: int, store_path: str, sync_dir: str) -> None:
    # A file store, not a port picked up front: the port can be taken again
    # before rank 0 binds it, and the test then fails at rendezvous.
    dist.init_process_group(
        "gloo",
        init_method=f"file://{store_path}",
        rank=rank,
        world_size=_WORLD,
    )
    try:
        from torch.distributed.device_mesh import init_device_mesh

        worker = SimpleNamespace(
            _engine=_ShardedEngine(init_device_mesh("cpu", (_WORLD,))),
            rank=rank,
            _ensure_weight_http_server=lambda _output_dir: "",
        )
        AtomActorWorker.export_state_dict_safetensors(worker, sync_dir)
    finally:
        dist.destroy_process_group()


def test_export_writes_whole_tensors_from_fsdp2_shards(tmp_path) -> None:
    store = tmp_path / "store"
    sync_dir = tmp_path / "sync"
    sync_dir.mkdir()
    mp.spawn(_export_rank, args=(str(store), str(sync_dir)), nprocs=_WORLD, join=True)

    from safetensors.torch import load_file

    loaded: dict[str, torch.Tensor] = {}
    for path in sorted(sync_dir.glob("model-*.safetensors")):
        loaded.update(load_file(str(path)))
    assert set(loaded) == set(_SHAPES)
    for name, shape in _SHAPES.items():
        torch.testing.assert_close(loaded[name], _full(name, shape))


_PARAMS = [
    ("model.embed_tokens.weight", torch.ones(6, 4)),
    ("model.norm.weight", torch.ones(8)),
]


class _RecordingEngine:
    """An export that records the engine's reload, each tensor it hands out and
    its offload, and raises where ``fail_at`` says: in ``get_per_tensor_param``
    itself (``"call"``) or on the second tensor (``"stream"``)."""

    def __init__(self, fail_at: str | None = None) -> None:
        self.fail_at = fail_at
        self.events: list[str] = []

    def get_per_tensor_param(self, **kwargs):
        self.events.append("reload")
        if self.fail_at == "call":
            raise RuntimeError("export failed")

        def params():
            for index, (name, tensor) in enumerate(_PARAMS):
                if self.fail_at == "stream" and index == 1:
                    raise RuntimeError("export failed")
                self.events.append(f"export {name}")
                yield name, tensor

        return params(), None

    def offload_exported_params(self) -> None:
        self.events.append("offload")


def _get_state_dict(worker, tmp_path):
    return AtomActorWorker.get_state_dict(worker)


def _send_weights_rdma(worker, tmp_path):
    return AtomActorWorker.send_weights_rdma(worker, version=1, bucket_size_mb=1)


def _export_state_dict_safetensors(worker, tmp_path, **kwargs):
    return AtomActorWorker.export_state_dict_safetensors(
        worker, str(tmp_path / "sync"), **kwargs
    )


@pytest.fixture
def export_worker(monkeypatch):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *args, **kwargs: None)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        rdma,
        "send_weight_stream",
        lambda group, weights, **kwargs: {"tensors": float(len(list(weights)))},
    )

    def make(fail_at=None):
        worker = SimpleNamespace(
            _engine=_RecordingEngine(fail_at),
            rank=0,
            _rdma_weight_group=object(),
            _ensure_weight_http_server=lambda _output_dir: "",
        )
        worker._broadcast_weights_rdma = functools.partial(
            AtomActorWorker._broadcast_weights_rdma, worker
        )
        return worker

    return make


@pytest.mark.parametrize(
    "export", [_get_state_dict, _send_weights_rdma, _export_state_dict_safetensors]
)
@pytest.mark.parametrize("fail_at", ["call", "stream"])
def test_an_export_that_raises_is_still_offloaded(
    export_worker, tmp_path, export, fail_at
) -> None:
    """``get_per_tensor_param`` reloads offloaded parameters before work that
    can raise in the call itself, so it runs inside the consumer's try."""
    worker = export_worker(fail_at)
    with pytest.raises(RuntimeError, match="export failed"):
        export(worker, tmp_path)
    assert worker._engine.events[0] == "reload"
    assert worker._engine.events[-1] == "offload"
    assert worker._engine.events.count("offload") == 1


def test_the_safetensors_export_is_offloaded_after_its_last_tensor(
    export_worker, tmp_path
) -> None:
    worker = export_worker()
    result = _export_state_dict_safetensors(worker, tmp_path)
    assert result["num_params"] == len(_PARAMS)
    assert worker._engine.events == [
        "reload",
        *(f"export {name}" for name, _ in _PARAMS),
        "offload",
    ]


def test_the_safetensors_export_is_offloaded_when_a_shard_write_fails(
    export_worker, tmp_path, monkeypatch
) -> None:
    """A shard fills before the stream ends, and writing it raises."""

    def failing_save_file(tensors, path):
        raise OSError("disk full")

    monkeypatch.setattr(safetensors.torch, "save_file", failing_save_file)
    worker = export_worker()
    with pytest.raises(OSError, match="disk full"):
        _export_state_dict_safetensors(worker, tmp_path, max_shard_bytes=1)
    assert worker._engine.events == [
        "reload",
        *(f"export {name}" for name, _ in _PARAMS),
        "offload",
    ]
